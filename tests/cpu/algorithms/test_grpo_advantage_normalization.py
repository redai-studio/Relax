# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""GRPO advantage normalization granularity (``args.advantage_normalization``).

The GRPO estimator historically returned raw broadcast advantages with no
normalization control. These tests pin the three modes: ``none`` (the
bit-identical default), ``token`` (divide each response's advantage by its
masked response-token count) and ``sequence`` (divide by the number of
responses in the batch), along with the guardrails: returns are never
rescaled, fully masked responses are not divided by zero, and requesting a
normalization that needs lengths without supplying any raises.
"""

from argparse import Namespace

import pytest
import torch

from relax.algorithms.advantages import advantage_grpo_broadcast

LENGTHS = [2, 4, 1]
SCALAR_REWARDS = [1.0, 2.0, 4.0]
FULL_MASKS = [[1, 1], [1, 1, 1, 1], [1]]


def _args(**overrides):
    args = Namespace()
    vars(args).update(overrides)
    return args


def _kl():
    return [torch.zeros(n, dtype=torch.float32) for n in LENGTHS]


def _masks(values=FULL_MASKS):
    return [torch.tensor(v, dtype=torch.float32) for v in values]


def _scalar_rewards():
    return torch.tensor(SCALAR_REWARDS, dtype=torch.float32)


def _token_rewards():
    return [torch.full((n,), r, dtype=torch.float32) for n, r in zip(LENGTHS, (3.0, 5.0, 7.0))]


def _assert_equal(actual, expected):
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected):
        assert torch.equal(got, want)


@pytest.mark.parametrize(
    "rewards",
    [_scalar_rewards(), _token_rewards()],
    ids=["scalar", "token-aligned"],
)
def test_unset_field_matches_none_mode(rewards):
    unset = advantage_grpo_broadcast(
        _args(), rewards=rewards, kl=_kl(), loss_masks=_masks(), response_lengths=list(LENGTHS)
    )
    explicit = advantage_grpo_broadcast(
        _args(advantage_normalization="none"),
        rewards=rewards,
        kl=_kl(),
        loss_masks=_masks(),
        response_lengths=list(LENGTHS),
    )
    _assert_equal(unset[0], explicit[0])
    _assert_equal(unset[1], explicit[1])
    # Historical behaviour: advantages carry the same values as returns.
    _assert_equal(explicit[0], explicit[1])


def test_token_mode_divides_by_masked_response_token_count():
    rewards = _token_rewards()
    # Masked counts are 2, 2 and 1 -- not the padded lengths 2, 4 and 1.
    adv, ret = advantage_grpo_broadcast(
        _args(advantage_normalization="token"),
        rewards=rewards,
        kl=_kl(),
        loss_masks=_masks([[1, 1], [1, 1, 0, 0], [1]]),
        response_lengths=list(LENGTHS),
    )
    _assert_equal(
        adv,
        [
            torch.tensor([1.5, 1.5]),
            torch.tensor([2.5, 2.5, 2.5, 2.5]),
            torch.tensor([7.0]),
        ],
    )
    # Returns keep the raw pass-through rewards; only advantages are rescaled.
    _assert_equal(ret, rewards)


@pytest.mark.parametrize(
    "rewards",
    [_scalar_rewards(), _token_rewards()],
    ids=["scalar", "token-aligned"],
)
def test_token_mode_falls_back_to_response_lengths(rewards):
    base_adv, _ = advantage_grpo_broadcast(
        _args(), rewards=rewards, kl=_kl(), loss_masks=None, response_lengths=list(LENGTHS)
    )
    adv, _ = advantage_grpo_broadcast(
        _args(advantage_normalization="token"),
        rewards=rewards,
        kl=_kl(),
        loss_masks=None,
        response_lengths=list(LENGTHS),
    )
    for i, length in enumerate(LENGTHS):
        assert torch.allclose(adv[i], base_adv[i] / length)


@pytest.mark.parametrize(
    "rewards",
    [_scalar_rewards(), _token_rewards()],
    ids=["scalar", "token-aligned"],
)
def test_sequence_mode_divides_by_response_count(rewards):
    base_adv, base_ret = advantage_grpo_broadcast(
        _args(), rewards=rewards, kl=_kl(), loss_masks=_masks(), response_lengths=list(LENGTHS)
    )
    adv, ret = advantage_grpo_broadcast(
        _args(advantage_normalization="sequence"),
        rewards=rewards,
        kl=_kl(),
        loss_masks=None,
        response_lengths=list(LENGTHS),
    )
    for i in range(len(LENGTHS)):
        assert torch.allclose(adv[i], base_adv[i] / len(LENGTHS))
    # Returns are never rescaled in any mode.
    _assert_equal(ret, base_ret)


def test_fully_masked_response_is_left_unscaled_and_finite():
    adv, _ = advantage_grpo_broadcast(
        _args(advantage_normalization="token"),
        rewards=_token_rewards(),
        kl=_kl(),
        loss_masks=_masks([[1, 1], [0, 0, 0, 0], [1]]),
        response_lengths=list(LENGTHS),
    )
    _assert_equal(adv[0], torch.tensor([1.5, 1.5]))
    # The all-zero mask would divide by zero; the sample stays raw instead.
    _assert_equal(adv[1], torch.tensor([5.0, 5.0, 5.0, 5.0]))
    _assert_equal(adv[2], torch.tensor([7.0]))
    assert all(torch.isfinite(sample).all() for sample in adv)


@pytest.mark.parametrize("mode", ["token", "sequence"])
def test_normalization_modes_require_masks_or_lengths(mode):
    with pytest.raises(ValueError, match="loss_masks"):
        advantage_grpo_broadcast(
            _args(advantage_normalization=mode),
            rewards=_scalar_rewards(),
            kl=_kl(),
            loss_masks=None,
            response_lengths=None,
        )


def test_unknown_mode_lists_allowed_values():
    with pytest.raises(ValueError, match="'none', 'token', 'sequence'"):
        advantage_grpo_broadcast(
            _args(advantage_normalization="batch"),
            rewards=_scalar_rewards(),
            kl=_kl(),
            loss_masks=_masks(),
            response_lengths=list(LENGTHS),
        )
