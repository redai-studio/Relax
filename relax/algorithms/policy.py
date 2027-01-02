# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Policy loss dispatch with shared sampled-token inputs.

The kernels in :mod:`relax.utils.training.ppo_utils` take different argument
lists. These adapters normalise them to ``fn(args, *, log_probs, ppo_kl,
advantages)`` so the caller can look one up by name instead of branching on the
algorithm. Score centering additionally consumes generation-time candidates
through its explicit optional context. FIPO needs response boundaries and
the full response when context parallelism shards the tokens.
"""

from collections.abc import Callable
from typing import Any

import torch

from relax.algorithms.fipo import FIPOConfig, compute_fipo_loss
from relax.algorithms.score_centering import compute_score_centering_loss
from relax.algorithms.spec import get_algorithm
from relax.utils.training.ppo_utils import (
    compute_cispo_loss,
    compute_m2po_loss,
    compute_policy_loss,
    compute_rloo_loss,
    compute_sapo_loss,
)


def policy_loss_ppo_clip(
    args: Any,
    *,
    log_probs: torch.Tensor,
    ppo_kl: torch.Tensor,
    advantages: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard clipped surrogate objective (GRPO, GSPO, PPO, REINFORCE++)."""
    return compute_policy_loss(ppo_kl, advantages, args.eps_clip, args.eps_clip_high)


def policy_loss_sapo(
    args: Any,
    *,
    log_probs: torch.Tensor,
    ppo_kl: torch.Tensor,
    advantages: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth trust region: sigmoid gating instead of a hard clip."""
    return compute_sapo_loss(
        ppo_kl=ppo_kl,
        advantages=advantages,
        tau_pos=args.sapo_tau_pos,
        tau_neg=args.sapo_tau_neg,
    )


def policy_loss_cispo(
    args: Any,
    *,
    log_probs: torch.Tensor,
    ppo_kl: torch.Tensor,
    advantages: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clipped importance ratio that preserves the gradient direction."""
    return compute_cispo_loss(
        log_probs=log_probs,
        ppo_kl=ppo_kl,
        advantages=advantages,
        eps_clip=args.eps_clip,
        eps_clip_high=args.eps_clip_high,
    )


def policy_loss_m2po(
    args: Any,
    *,
    log_probs: torch.Tensor,
    ppo_kl: torch.Tensor,
    advantages: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, float, float, float, float]:
    """Adaptive asymmetric clipping from a harmful-token KL² budget."""
    return compute_m2po_loss(
        ppo_kl=ppo_kl,
        advantages=advantages,
        kl2_budget=args.m2po_kl2_budget,
        miniclip_low=args.m2po_miniclip_low,
        miniclip_high=args.m2po_miniclip_high,
    )


def policy_loss_fipo(
    args: Any,
    *,
    log_probs: torch.Tensor,
    ppo_kl: torch.Tensor,
    advantages: torch.Tensor,
    fipo_context: dict[str, Any],
) -> tuple[torch.Tensor, ...]:
    """Weight the clipped token surrogate by detached future KL influence."""
    eps_clip_high = args.eps_clip if args.eps_clip_high is None else args.eps_clip_high
    loss, clipfrac, metrics = compute_fipo_loss(
        ppo_kl=ppo_kl,
        advantages=advantages,
        eps_clip=args.eps_clip,
        eps_clip_high=eps_clip_high,
        config=FIPOConfig.from_args(args),
        **fipo_context,
    )
    return (
        loss,
        clipfrac,
        metrics["fipo_future_kl_mean"],
        metrics["fipo_influence_weight_mean"],
        metrics["fipo_safety_keep_ratio"],
        metrics["fipo_clipfrac"],
    )


def policy_loss_rloo(
    args: Any,
    *,
    log_probs: torch.Tensor,
    ppo_kl: torch.Tensor,
    advantages: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unclipped REINFORCE objective: ``-stopgrad(A) * log pi(y)``.

    ``ppo_kl`` is accepted and deliberately unused. Every other variant here
    corrects for the policy having moved since the rollout; this one has no
    such term, which is exactly why ``rloo`` declares
    ``requires_on_policy_updates`` -- the correction is missing from the maths,
    so it has to be guaranteed by the configuration instead.
    """
    return compute_rloo_loss(log_probs=log_probs, advantages=advantages)


def policy_loss_score_centering(
    args: Any,
    *,
    log_probs: torch.Tensor,
    ppo_kl: torch.Tensor,
    advantages: torch.Tensor,
    score_centering_context: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    """Center the weighted score using the generation-time candidate
    distribution."""
    loss, metrics = compute_score_centering_loss(
        log_probs=log_probs,
        advantages=advantages,
        **score_centering_context,
        mode=args.score_centering_is,
        tis_clip=args.score_centering_tis_clip,
        mis_low=args.score_centering_mis_low,
        mis_high=args.score_centering_mis_high,
    )
    mask = score_centering_context["loss_mask"].to(loss.dtype)
    denominator = mask.sum().clamp_min(1)
    return loss, torch.zeros_like(loss), *((value * mask).sum() / denominator for value in metrics.values())


POLICY_LOSS_FNS: dict[str, Callable[..., tuple[Any, ...]]] = {
    "ppo_clip": policy_loss_ppo_clip,
    "sapo": policy_loss_sapo,
    "cispo": policy_loss_cispo,
    "m2po": policy_loss_m2po,
    "fipo": policy_loss_fipo,
    "rloo": policy_loss_rloo,
    "score_centering": policy_loss_score_centering,
}


def compute_policy_loss_for(
    args: Any,
    *,
    log_probs: torch.Tensor,
    ppo_kl: torch.Tensor,
    advantages: torch.Tensor,
    score_centering_context: dict[str, torch.Tensor] | None = None,
    fipo_context: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Dispatch the registered policy loss and name its scalar and per-token diagnostics."""
    spec = get_algorithm(args.advantage_estimator)
    extra = {}
    if spec.policy_loss_fn == "score_centering":
        if score_centering_context is None:
            raise ValueError("Score centering requires rollout and current candidate log-probabilities")
        extra["score_centering_context"] = score_centering_context
    if spec.policy_loss_fn == "fipo":
        if fipo_context is None:
            raise ValueError(
                "FIPO policy loss requires fipo_context with per-sample loss masks and sequence boundaries"
            )
        extra["fipo_context"] = fipo_context
    pg_loss, pg_clipfrac, *metric_values = POLICY_LOSS_FNS[spec.policy_loss_fn](
        args,
        log_probs=log_probs,
        ppo_kl=ppo_kl,
        advantages=advantages,
        **extra,
    )
    scalar_count = len(spec.policy_scalar_metric_names)
    expected_count = scalar_count + len(spec.policy_token_metric_names)
    if len(metric_values) != expected_count:
        kind = "metrics" if spec.policy_token_metric_names else "scalar metrics"
        raise ValueError(
            f"Policy loss {spec.policy_loss_fn!r} for algorithm {spec.name!r} returned "
            f"{len(metric_values)} {kind}, but its spec declares {expected_count}."
        )
    policy_metrics: dict[str, torch.Tensor] = {}
    for name, value in zip(spec.policy_scalar_metric_names, metric_values[:scalar_count], strict=True):
        value = torch.as_tensor(value, device=ppo_kl.device)
        if value.numel() != 1:
            raise ValueError(
                f"Policy loss {spec.policy_loss_fn!r} metric {name!r} must be scalar, got shape {value.shape}."
            )
        if value.is_complex():
            raise ValueError(f"Policy loss {spec.policy_loss_fn!r} metric {name!r} must be real-valued.")
        # loss.py stacks every metric with a float32 denominator. Normalising
        # here prevents one adapter's float64/int/bool diagnostic from
        # promoting the whole logging vector (and its distributed reduction).
        policy_metrics[name] = value.reshape(()).to(dtype=torch.float32).detach()
    for name, value in zip(spec.policy_token_metric_names, metric_values[scalar_count:], strict=True):
        if not isinstance(value, torch.Tensor) or value.shape != ppo_kl.shape:
            raise ValueError(
                f"Policy loss {spec.policy_loss_fn!r} metric {name!r} must be a tensor matching ppo_kl.shape "
                f"{ppo_kl.shape}."
            )
        if value.is_complex():
            raise ValueError(f"Policy loss {spec.policy_loss_fn!r} metric {name!r} must be real-valued.")
        policy_metrics[name] = value.to(device=ppo_kl.device, dtype=torch.float32).detach()
    return pg_loss, pg_clipfrac, policy_metrics
