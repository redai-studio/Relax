# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Advantage estimators as pure functions shared by both execution paths.

The colocate path calls these from ``relax.backends.megatron.loss`` inside the
Megatron worker; the fully-async path calls them from the
``relax.components.advantages`` Ray Serve deployment.  Keeping the maths here
means the two call sites differ only in what surrounds them: the pipeline-stage
early return, in-place write-back versus nested-tensor packing, and the
optional advantage whitening.

Any group-wise reward standardisation happens earlier, on the rollout side
(see :mod:`relax.algorithms.rewards`). By the time an estimator runs,
``rewards`` holds one processed scalar or token-aligned tensor per sample.
"""

from collections.abc import Callable
from typing import Any

import torch

from relax.algorithms.spec import get_algorithm
from relax.utils.training.ppo_utils import (
    get_advantages_and_returns_batch,
    get_grpo_returns,
    get_reinforce_plus_plus_baseline_advantages,
    get_reinforce_plus_plus_returns,
)


def _as_reward_tensor(rewards: Any, kl: list[torch.Tensor]) -> torch.Tensor:
    if isinstance(rewards, torch.Tensor):
        return rewards.detach().to(dtype=torch.float32, device=kl[0].device, copy=True)
    return torch.tensor(rewards, dtype=torch.float32, device=kl[0].device)


ADVANTAGE_NORMALIZATION_MODES = ("none", "token", "sequence")


def apply_advantage_normalization(
    advantages: list[torch.Tensor],
    mode: str,
    loss_masks: list[torch.Tensor] | None = None,
    response_lengths: list[int] | None = None,
    global_response_count: int | None = None,
) -> list[torch.Tensor]:
    """Rescale broadcast advantages at a configurable granularity.

    ``"none"`` returns the inputs untouched, preserving the historical GRPO
    behaviour.  ``"token"`` divides each sample's advantage by that sample's
    masked response-token count (``loss_masks[i].sum()``, falling back to
    ``response_lengths[i]`` when loss masks are absent), removing the
    length-dependent gradient weighting with the per-token loss reducer.
    Sequence normalization requires the logical response count for the whole
    optimizer update. Fully masked responses retain their original values.
    """
    if mode == "none":
        return advantages
    if mode not in ADVANTAGE_NORMALIZATION_MODES:
        raise ValueError(f"advantage_normalization must be one of {ADVANTAGE_NORMALIZATION_MODES}; got {mode!r}.")
    if mode == "sequence":
        if type(global_response_count) is not int or global_response_count <= 0:
            raise ValueError("sequence advantage normalization requires the global response count for the update")
        return [advantage / global_response_count for advantage in advantages]
    if loss_masks is not None:
        return [
            advantage / mask.sum().clamp_min(1).to(device=advantage.device)
            for advantage, mask in zip(advantages, loss_masks, strict=True)
        ]
    if response_lengths is not None:
        return [advantage / max(length, 1) for advantage, length in zip(advantages, response_lengths, strict=True)]
    raise ValueError("token advantage normalization requires loss_masks or response_lengths")


def advantage_grpo_broadcast(
    args: Any,
    *,
    rewards,
    kl,
    loss_masks: list[torch.Tensor] | None = None,
    response_lengths: list[int] | None = None,
    global_response_count: int | None = None,
    **_unused,
):
    """Broadcast scalar rewards or pass through token-aligned rewards.

    ``args.advantage_normalization`` (optional, default ``"none"``) rescales
    the broadcast advantages via :func:`apply_advantage_normalization`;
    returns are never rescaled.
    """
    if isinstance(rewards, list) and rewards and isinstance(rewards[0], torch.Tensor):
        reward_values = [reward.detach().to(dtype=torch.float32, device=kl[0].device, copy=True) for reward in rewards]
    else:
        reward_values = _as_reward_tensor(rewards, kl)
    returns = get_grpo_returns(reward_values, kl)
    advantages = list(returns)  # separate list so rebinding one does not move the other
    advantages = apply_advantage_normalization(
        advantages,
        getattr(args, "advantage_normalization", "none"),
        loss_masks=loss_masks,
        response_lengths=response_lengths,
        global_response_count=global_response_count,
    )
    return advantages, returns


def advantage_reinforce_plus_plus(args: Any, *, rewards, kl, loss_masks, response_lengths, total_lengths, **_unused):
    """Discounted returns for REINFORCE++
    (https://arxiv.org/pdf/2501.03262)."""
    reward_tensor = _as_reward_tensor(rewards, kl)
    returns = get_reinforce_plus_plus_returns(
        rewards=reward_tensor,
        kl=kl,
        loss_masks=loss_masks,
        response_lengths=response_lengths,
        total_lengths=total_lengths,
        kl_coef=args.kl_coef,
        gamma=args.gamma,
    )
    advantages = list(returns)
    return advantages, returns


def advantage_reinforce_plus_plus_baseline(args: Any, *, rewards, kl, loss_masks, **_unused):
    """REINFORCE++ with a group baseline already subtracted upstream.

    No ``kl_coef``: this estimator keeps the KL penalty out of the advantage
    (``_validate_reinforce_plus_plus_args`` requires ``--kl-coef 0`` and an
    independent k2 loss instead), and the helper dropped the parameter to
    match.
    """
    reward_tensor = _as_reward_tensor(rewards, kl)
    advantages = get_reinforce_plus_plus_baseline_advantages(
        rewards=reward_tensor,
        kl=kl,
        loss_masks=loss_masks,
    )
    # NOTE(dev): returns aliases the same list object, matching the pre-refactor
    # behaviour. On-policy distillation rebinds slots of the advantages list and
    # both views are expected to observe that.
    return advantages, advantages


def advantage_gae(
    args: Any,
    *,
    rewards,
    kl,
    values,
    response_lengths,
    total_lengths,
    padded_total_lengths=None,
    **_unused,
):
    """Generalised advantage estimation (PPO).

    ``padded_total_lengths`` is what the two call sites disagree on, and it is
    load-bearing rather than cosmetic: under bshd ``qkv_format``, VL models or
    unsplit forward, the sequences were padded before the forward pass, so CP
    un-sharding inside ``get_advantages_and_returns_batch`` has to slice at the
    padded offsets.  Passing ``None`` there does not raise — it silently reads
    the wrong token positions.  The Megatron path computes the value via
    ``maybe_padded_total_lengths`` and passes it; the ``Advantages`` deployment
    has no equivalent and passes ``None``, which is the behaviour it had before
    this handler existed.
    """
    from megatron.core import mpu

    shaped_rewards = []
    cp_rank = mpu.get_context_parallel_rank()
    for reward, k in zip(rewards, kl, strict=False):
        k *= -args.kl_coef
        if cp_rank == 0:
            k[-1] += reward
        shaped_rewards.append(k)
    return get_advantages_and_returns_batch(
        total_lengths,
        response_lengths,
        values,
        shaped_rewards,
        args.gamma,
        args.lambd,
        padded_total_lengths=padded_total_lengths,
    )


ADVANTAGE_FNS: dict[str, Callable[..., tuple[list[torch.Tensor], list[torch.Tensor]]]] = {
    "grpo_broadcast": advantage_grpo_broadcast,
    "reinforce_plus_plus": advantage_reinforce_plus_plus,
    "reinforce_plus_plus_baseline": advantage_reinforce_plus_plus_baseline,
    "gae": advantage_gae,
}


def compute_advantages_and_returns(
    args: Any,
    *,
    rewards,
    kl: list[torch.Tensor],
    loss_masks: list[torch.Tensor] | None = None,
    response_lengths: list[int] | None = None,
    total_lengths: list[int] | None = None,
    values: list[torch.Tensor] | None = None,
    padded_total_lengths: list[int] | None = None,
    global_response_count: int | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Dispatch to the estimator registered for ``args.advantage_estimator``.

    ``padded_total_lengths`` is likewise call-site specific: only the Megatron
    path can compute it, and only GAE consumes it. Every parameter here is
    keyword-only and every estimator absorbs the rest, so a call site that
    cannot supply one omits it rather than inventing a value.
    """
    spec = get_algorithm(args.advantage_estimator)
    mode = getattr(args, "advantage_normalization", "none")
    if mode != "none" and spec.name != "grpo":
        raise ValueError("advantage_normalization is supported only for GRPO")
    if mode == "token" and (
        not getattr(args, "calculate_per_token_loss", False)
        or getattr(args, "custom_pg_loss_reducer_function_path", None) is not None
    ):
        raise ValueError("token advantage normalization requires the default per-token loss reducer")
    fn = ADVANTAGE_FNS[spec.advantage_fn]
    return fn(
        args,
        rewards=rewards,
        kl=kl,
        loss_masks=loss_masks,
        response_lengths=response_lengths,
        total_lengths=total_lengths,
        values=values,
        padded_total_lengths=padded_total_lengths,
        global_response_count=global_response_count,
    )
