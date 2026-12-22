# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU equivalence checks; CP shards are simulated without distributed
collectives."""

import pytest
import torch
import torch.nn.functional as F

from tests.cpu.backends.megatron.test_score_centering_loss import _args, _backend


class _MainGradLinear(torch.autograd.Function):
    """CPU analogue of the projection's fused FP32 weight-gradient
    accumulation."""

    @staticmethod
    def forward(ctx, hidden, weight):
        ctx.save_for_backward(hidden, weight)
        return F.linear(hidden, weight)

    @staticmethod
    def backward(ctx, grad):
        hidden, weight = ctx.saved_tensors
        weight.main_grad.addmm_(grad.flatten(0, -2).float().T, hidden.flatten(0, -2).float())
        return grad @ weight, None


def _local_hidden(hidden, lengths, padded_lengths, cp_size, cp_rank):
    if cp_size == 1:
        return hidden.unsqueeze(0)
    # Independent construction of Bridge's two equal zigzag shards per sample.
    shards = []
    for sample, padded_length in zip(hidden.split(lengths), padded_lengths, strict=True):
        padded = F.pad(sample, (0, 0, 0, padded_length - sample.size(0)))
        chunks = padded.reshape(2 * cp_size, -1, sample.size(-1))
        shards.extend((chunks[cp_rank], chunks[2 * cp_size - cp_rank - 1]))
    return torch.cat(shards).unsqueeze(0)


@pytest.mark.parametrize("cp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("dtype,entropy_coef", [(torch.float32, 0.0), (torch.bfloat16, 0.03)])
def test_policy_loss_and_accumulated_gradients_match_dense(monkeypatch, cp_size, dtype, entropy_coef):
    """Two microbatches, padding, masked response tokens and empty CP ranks."""
    cpu_loss, cp_utils = _backend(monkeypatch)
    args = _args(
        advantage_estimator="grpo",
        use_opd=False,
        opd_token_selection=None,
        eps_clip=0.2,
        eps_clip_high=0.2,
        entropy_coef=entropy_coef,
        sft_logits_chunk_size=3,
        calculate_per_token_loss=True,
        global_batch_size=4,
        recompute_loss_function=False,
    )
    generator = torch.Generator().manual_seed(314)
    lengths, response_lengths, padded_lengths = [29, 47], [5, 17], [64, 64]
    tokens = [torch.randint(0, 19, (n,), generator=generator) for n in lengths]
    hidden_values = [torch.randn(sum(lengths), 7, generator=generator).to(dtype) for _ in range(2)]
    weight_value = (torch.randn(19, 7, generator=generator) * 0.15).to(dtype)
    masks = [torch.ones(n) for n in response_lengths]
    masks[1][::4] = 0
    advantages = [torch.linspace(-0.8, 1.2, n) for n in response_lengths]
    results = []

    for response_only in (False, True):
        weight = weight_value.clone().requires_grad_()
        weight.main_grad = torch.zeros_like(weight, dtype=torch.float32)
        hidden_states = [value.clone().requires_grad_() for value in hidden_values]
        losses, metrics, normalizers = [], [], []

        for hidden in hidden_states:
            for cp_rank in range(cp_size):
                local = _local_hidden(hidden, lengths, padded_lengths, cp_size, cp_rank)
                local.retain_grad()
                cp_kwargs = {"dynamic_cp_size": cp_size, "dynamic_cp_rank": cp_rank}
                inputs = {
                    "unconcat_tokens": tokens,
                    "total_lengths": lengths,
                    "response_lengths": response_lengths,
                    "padded_total_lengths": padded_lengths if cp_size > 1 else None,
                    "cp_output_is_zigzag": cp_size > 1,
                    **cp_kwargs,
                }
                with torch.no_grad():
                    _, reference = cpu_loss.get_log_probs_and_entropy(
                        F.linear(local, weight).float(), args=args, **inputs
                    )
                batch = {
                    **inputs,
                    "loss_masks": masks,
                    "log_probs": [lp + 0.05 for lp in reference["log_probs"]],
                    "advantages": [
                        cp_utils.slice_log_prob_with_cp(
                            advantage,
                            length,
                            response_length,
                            padded_total_length=padded_length,
                            **cp_kwargs,
                        )
                        for advantage, length, response_length, padded_length in zip(
                            advantages, lengths, response_lengths, padded_lengths, strict=True
                        )
                    ],
                }
                projected_rows = []

                def head(values):
                    assert values.dtype == dtype
                    assert values.ndim == 3 and values.size(1) == 1
                    projected_rows.append(values.size(0))
                    return _MainGradLinear.apply(values, weight), None

                loss, normalizer, log = cpu_loss.loss_function(
                    args,
                    batch,
                    num_microbatches=2,
                    logits=local if response_only else _MainGradLinear.apply(local, weight).float(),
                    lm_head_forward=head if response_only else None,
                )
                loss.backward()
                assert local.grad is not None
                if normalizer.item() == 0:
                    assert loss.item() == 0
                    assert torch.count_nonzero(local.grad).item() == 0
                    assert projected_rows == ([1, 1] if response_only else [])
                elif response_only:
                    assert projected_rows
                    assert all(0 < n <= args.sft_logits_chunk_size for n in projected_rows)
                losses.append(loss.detach())
                metrics.append(log["values"])
                normalizers.append(normalizer)

        assert sum(n.item() for n in normalizers) == 2 * sum(mask.sum().item() for mask in masks)
        results.append(
            (
                torch.stack(losses),
                torch.stack(metrics),
                weight.main_grad,
                [hidden.grad for hidden in hidden_states],
            )
        )

    dense, response = results
    tolerances = {"atol": 4e-3, "rtol": 2e-2} if dtype == torch.bfloat16 else {"atol": 2e-6, "rtol": 2e-5}
    for actual, expected in zip(response[:3], dense[:3], strict=True):
        torch.testing.assert_close(actual, expected, **tolerances)
    for actual, expected in zip(response[3], dense[3], strict=True):
        torch.testing.assert_close(actual, expected, **tolerances)
