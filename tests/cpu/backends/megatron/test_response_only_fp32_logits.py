# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tests.cpu.backends.megatron.test_mtp_cp_layout_cpu import ROOT, load_functions
from tests.cpu.backends.megatron.test_score_centering_loss import _args, _backend


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("cp_size,cp_rank", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_response_only_cast_matches_full_cast_loss_and_gradients(monkeypatch, dtype, cp_size, cp_rank, temperature):
    backend, _ = _backend(monkeypatch, rank=cp_rank, cp_size=cp_size)
    monkeypatch.setenv("RELAX_RESPONSE_ONLY_FP32_LOGITS", "1")
    calculate = backend.calculate_log_probs_and_entropy

    def token_metrics(logits, tokens, *args, **kwargs):
        assert logits.dtype == torch.float32
        return calculate(logits, tokens, *args, **kwargs)

    monkeypatch.setattr(backend, "calculate_log_probs_and_entropy", token_metrics)
    args = _args(
        advantage_estimator="grpo",
        rollout_temperature=temperature,
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        use_opd=False,
    )
    # The first response uses both local chunks on CP rank 0. The second
    # response is wholly on CP rank 1 (its predictor rows are 6 through 9).
    lengths = [16, 11]
    padded = [16, 16] if cp_size > 1 else None
    kwargs = dict(
        args=args,
        total_lengths=lengths,
        response_lengths=[13, 4],
        padded_total_lengths=padded,
        unconcat_tokens=[torch.arange(length) % 19 for length in lengths],
        with_entropy=True,
    )
    logits = torch.randn(1, sum(padded or lengths) // cp_size, 19, generator=torch.Generator().manual_seed(17))
    logits = logits.to(dtype).requires_grad_()
    legacy_logits = logits.detach().clone().requires_grad_()
    _, actual = backend.get_log_probs_and_entropy(logits, **kwargs)
    _, expected = backend.get_log_probs_and_entropy(legacy_logits.float(), **kwargs)

    if cp_size == 2 and cp_rank == 0:
        assert actual["log_probs"][1].numel() == 0
    for key in ("log_probs", "entropy"):
        for current, prior in zip(actual[key], expected[key], strict=True):
            torch.testing.assert_close(current, prior, atol=0, rtol=0)

    def objective(metrics):
        return sum(t.sum() for t in metrics["log_probs"]) - 0.2 * sum(t.sum() for t in metrics["entropy"])

    objective(actual).backward()
    objective(expected).backward()
    torch.testing.assert_close(logits.grad, legacy_logits.grad, atol=0, rtol=0)
    assert torch.count_nonzero(logits.grad)


@pytest.mark.parametrize(
    "overrides",
    [
        {"advantage_estimator": "score_centering"},
        {"loss_type": "sft"},
        {"loss_type": "value_loss"},
        {"loss_type": "custom_loss"},
        {"task_type": "seq_cls"},
        {"task_type": "embedding"},
        {"use_opd": True},
        {"mtp_only_training": True},
        {"bf16": False},
    ],
)
def test_response_only_cast_scope(monkeypatch, overrides):
    backend, _ = _backend(monkeypatch)
    opts = {"advantage_estimator": "grpo", "bf16": True}
    monkeypatch.delenv("RELAX_RESPONSE_ONLY_FP32_LOGITS", raising=False)
    assert not backend.use_response_only_fp32_logits(_args(**opts))
    monkeypatch.setenv("RELAX_RESPONSE_ONLY_FP32_LOGITS", "1")
    assert backend.use_response_only_fp32_logits(_args(**opts))
    assert not backend.use_response_only_fp32_logits(_args(**(opts | overrides)))


@pytest.mark.parametrize("cp_size,cp_rank", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("empty_shard", [False, True])
@pytest.mark.parametrize("entropy_coef", [0.0, 0.1])
def test_chunked_grpo_main_head_loss_and_gradients(monkeypatch, cp_size, cp_rank, empty_shard, entropy_coef):
    backend, _ = _backend(monkeypatch, rank=cp_rank, cp_size=cp_size)
    monkeypatch.setenv("RELAX_RESPONSE_ONLY_FP32_LOGITS", "1")
    args = _args(
        advantage_estimator="grpo",
        bf16=True,
        use_opd=False,
        opd_token_selection=None,
        eps_clip=0.2,
        eps_clip_high=0.2,
        sft_logits_chunk_size=3,
        entropy_coef=entropy_coef,
        overlap_grad_reduce=True,
        recompute_loss_function=False,
    )
    lengths = [11, 11] if empty_shard else [16, 11]
    response_lengths = [0, 0] if empty_shard else [13, 4]
    if empty_shard and (cp_size, cp_rank) == (2, 0):
        response_lengths = [4, 4]  # Score on the other CP rank while this one has no response rows.
    padded = [16, 16] if cp_size > 1 else None
    kwargs = dict(
        args=args,
        total_lengths=lengths,
        response_lengths=response_lengths,
        padded_total_lengths=padded,
        unconcat_tokens=[torch.arange(length) % 19 for length in lengths],
    )
    torch.manual_seed(25)
    hidden = torch.randn(1, sum(padded or lengths) // cp_size, 8).bfloat16().requires_grad_()
    reference_hidden = hidden.detach().clone().requires_grad_()
    # Model-precision logits with FP32 accumulation for the head gradient.
    weight = torch.randn(19, 8).bfloat16().float().requires_grad_()
    reference_weight = weight.detach().clone().requires_grad_()
    reference = F.linear(reference_hidden.float(), reference_weight).bfloat16()
    call_sizes = []

    def head(states):
        call_sizes.append(states.size(0))
        return F.linear(states.float(), weight).bfloat16(), None

    head._relax_grpo_response_head = True
    head._relax_chunked_grad_overlap_safe = True
    with torch.no_grad():
        _, expected = backend.get_log_probs_and_entropy(reference, **kwargs, with_entropy=True)
        _, actual = backend.get_log_probs_and_entropy(hidden, **kwargs, with_entropy=True, lm_head_forward=head)
        for key in expected:
            for got, want in zip(actual[key], expected[key], strict=True):
                torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert sum(call_sizes) == sum(lp.numel() for lp in expected["log_probs"])
    call_sizes.clear()
    token_count = sum(lp.numel() for lp in expected["log_probs"])
    loss_masks = [(torch.arange(length) % 3 != 1).float() for length in response_lengths]
    batch = {
        "total_lengths": lengths,
        "response_lengths": response_lengths,
        "padded_total_lengths": padded,
        "unconcat_tokens": kwargs["unconcat_tokens"],
        "log_probs": [lp + 0.05 for lp in expected["log_probs"]],
        "advantages": torch.linspace(-0.9, 1.1, token_count),
        "loss_masks": loss_masks,
    }
    reducer = backend.get_sum_of_sample_mean(lengths, response_lengths, loss_masks, padded_total_lengths=padded)
    want_loss, want_metrics = backend._compute_loss_and_metrics(
        args, batch, reference, reducer, is_embedding=False, lm_head_forward=None
    )
    got_loss, got_metrics = backend._compute_loss_and_metrics(
        args, batch, hidden, reducer, is_embedding=False, lm_head_forward=head
    )
    torch.testing.assert_close(got_loss, want_loss, rtol=0, atol=0)
    torch.testing.assert_close(got_metrics, want_metrics, rtol=0, atol=0)
    assert max(call_sizes) <= args.sft_logits_chunk_size
    assert sum(call_sizes) == max(1, token_count)
    got_loss.backward()
    want_loss.backward()
    torch.testing.assert_close(hidden.grad, reference_hidden.grad, rtol=0, atol=0)
    torch.testing.assert_close(weight.grad, reference_weight.grad, rtol=2e-5, atol=1e-6)
    assert sum(call_sizes) == 2 * max(1, token_count)


def test_chunked_grpo_main_bypass_preserves_detached_mtp_calls(monkeypatch):
    backend, _ = _backend(monkeypatch)
    from relax.utils.env import Envs

    namespace = load_functions(
        ROOT / "relax/backends/megatron/model.py",
        ["_find_lm_output_layer", "_bypass_output_layer", "_use_grpo_response_head"],
        {
            "Envs": Envs,
            "mpu": backend.mpu,
            "torch": torch,
            "unwrap_model": lambda model: model,
            "supports_selective_head_rows": lambda *_: False,
            "use_response_only_fp32_logits": backend.use_response_only_fp32_logits,
        },
    )
    use_head = namespace["_use_grpo_response_head"]
    args = _args(
        advantage_estimator="grpo",
        bf16=True,
        use_opd=False,
        enable_mtp_training=True,
        mtp_detach_paths=("lm-head",),
        untie_embeddings_and_output_weights=True,
    )
    monkeypatch.setenv("RELAX_RESPONSE_ONLY_FP32_LOGITS", "1")
    monkeypatch.delenv("RELAX_GRPO_CHUNKED_LM_HEAD", raising=False)
    assert not use_head(args)
    monkeypatch.setenv("RELAX_GRPO_CHUNKED_LM_HEAD", "1")
    assert use_head(args)
    with pytest.raises(ValueError, match="detach"):
        use_head(_args(**(vars(args) | {"mtp_detach_paths": ()})))

    class Head(torch.nn.Linear):
        sequence_parallel = False
        tp_group = object()

        def forward(self, hidden, weight=None, runtime_gather_output=None):
            return F.linear(hidden, self.weight if weight is None else weight), None

    head = Head(4, 7, bias=False)
    model = SimpleNamespace(output_layer=head)
    hidden = torch.randn(5, 1, 4, requires_grad=True)
    with contextmanager(namespace["_bypass_output_layer"])(model, grpo_response_head=True) as project:
        for start in (0, 1, 3):
            mtp_logits, _ = head(hidden[start:], weight=head.weight.detach())
            assert mtp_logits.shape == (5 - start, 1, 7)
        passthrough, _ = head(hidden)
        assert passthrough is hidden
    assert project._relax_grpo_response_head
    main_logits, _ = project(hidden[:2])
    torch.testing.assert_close(main_logits, head(hidden[:2])[0], rtol=0, atol=0)
