# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Future-KL Influenced Policy Optimization (FIPO), arXiv:2603.19835, Eqs. (4)-(7)."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from numbers import Real
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Any

    import torch


FIPO_KL_MODES = frozenset({"k1", "k2", "k3"})


def _finite(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"FIPO {name} must be a finite real number")


def _validate_scan(decay_rate: float, gamma: float | None, chunk_size: int) -> None:
    _finite("decay_rate", decay_rate)
    if decay_rate <= 0:
        raise ValueError("FIPO decay_rate must be positive")
    if gamma is not None:
        _finite("gamma", gamma)
        if not 0 <= gamma <= 1:
            raise ValueError("FIPO gamma must be in [0, 1]")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("FIPO chunk_size must be a positive integer")


@dataclass(frozen=True)
class FIPOConfig:
    """Discount, influence bounds and dual-clip settings for one policy update."""

    decay_rate: float = 32.0
    gamma: float | None = None
    alpha: float = 1.0
    kl_mode: str = "k1"
    clip_low: float | None = 1.0
    clip_high: float | None = 1.2
    safety_threshold: float | None = 2.0
    safety_min_weight: float = 0.8
    dual_clip: float | None = 3.0
    dual_clip_participation_mask: bool = True
    max_future_kl: float = 20.0
    chunk_size: int = 128

    def __post_init__(self) -> None:
        """Validate CLI arguments and untyped configuration overrides alike."""
        _validate_scan(self.decay_rate, self.gamma, self.chunk_size)
        if not isinstance(self.kl_mode, str) or self.kl_mode not in FIPO_KL_MODES:
            raise ValueError("FIPO kl_mode must be k1, k2 or k3")
        if not isinstance(self.dual_clip_participation_mask, bool):
            raise ValueError("FIPO dual_clip_participation_mask must be a boolean")
        for name in ("alpha", "safety_min_weight", "max_future_kl"):
            _finite(name, getattr(self, name))
        for name in ("clip_low", "clip_high", "safety_threshold", "dual_clip"):
            value = getattr(self, name)
            if value is not None:
                _finite(name, value)
        if self.alpha < 0:
            raise ValueError("FIPO alpha must be non-negative")
        if (self.clip_low is not None and self.clip_low < 0) or (self.clip_high is not None and self.clip_high < 0):
            raise ValueError("FIPO clip_low and clip_high must be non-negative")
        if self.clip_low is not None and self.clip_high is not None and self.clip_low > self.clip_high:
            raise ValueError("FIPO clip_low must not exceed clip_high")
        if self.safety_threshold is not None and self.safety_threshold <= 0:
            raise ValueError("FIPO safety_threshold must be positive")
        if not 0 <= self.safety_min_weight <= 1:
            raise ValueError("FIPO safety_min_weight must be in [0, 1]")
        if self.dual_clip is not None and self.dual_clip <= 1:
            raise ValueError("FIPO dual_clip must exceed 1")
        if self.max_future_kl <= 0:
            raise ValueError("FIPO max_future_kl must be positive")

    @classmethod
    def from_args(cls, args: Any) -> FIPOConfig:
        """Read prefixed arguments, preserving explicit None overrides."""
        return cls(**{f.name: getattr(args, f"fipo_{f.name}", f.default) for f in fields(cls)})

    @property
    def effective_gamma(self) -> float:
        """Return the explicit discount or derive it from the token half-life."""
        return self.gamma if self.gamma is not None else 2.0 ** (-1.0 / self.decay_rate)


def _compute_dtype(tensor: torch.Tensor) -> torch.dtype:
    import torch

    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def compute_per_token_kl(ppo_kl: torch.Tensor, kl_mode: str = "k1", *, log_ratio_clamp: float = 20.0) -> torch.Tensor:
    """Evaluate the KL estimator using Relax's old-minus-current log probabilities."""
    log_ratio = (-ppo_kl.to(_compute_dtype(ppo_kl))).clamp(-log_ratio_clamp, log_ratio_clamp)
    if kl_mode == "k1":
        return log_ratio
    if kl_mode == "k2":
        return 0.5 * log_ratio.square()
    if kl_mode == "k3":
        return (-log_ratio).exp() - 1.0 + log_ratio
    raise ValueError(f"Unknown FIPO kl_mode: {kl_mode!r}")


def compute_discounted_future_kl(
    per_token_kl: torch.Tensor,
    response_mask: torch.Tensor | None = None,
    participation_mask: torch.Tensor | None = None,
    *,
    decay_rate: float = 32.0,
    gamma: float | None = None,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Scan independent response rows from right to left, including the current token.

    Only the triangular kernel within a block is materialized. A single suffix
    value per row carries all later blocks, so work is O(B L C) and storage is
    O(B L + C²) for block width C. Masked positions still consume a discount step.
    """
    import torch

    _validate_scan(decay_rate, gamma, chunk_size)
    if per_token_kl.ndim != 2:
        raise ValueError("FIPO scan requires a 2D (batch, length) tensor")
    for mask in (response_mask, participation_mask):
        if mask is not None and mask.shape != per_token_kl.shape:
            raise ValueError("FIPO scan masks must match the per_token_kl shape")

    device = per_token_kl.device
    dtype = _compute_dtype(per_token_kl)
    with torch.autocast(device_type=device.type, enabled=False):
        values = per_token_kl.to(dtype)
        if not values.numel():
            return values
        active = response_mask > 0 if response_mask is not None else torch.ones_like(values, dtype=torch.bool)
        participates = active if participation_mask is None else active & (participation_mask > 0)
        values = torch.where(participates, values, 0.0)
        batch, length = values.shape
        width = min(length, chunk_size)
        if gamma == 0:
            return values
        positions = torch.arange(width, device=device)
        # Keep the diagonal exactly one even when the half-life rounds to zero.
        # Evaluate each distance directly to avoid compounding a rounded fp32 gamma.
        distances = torch.arange(1, width + 1, device=device, dtype=dtype)
        powers = values.new_ones(width + 1)
        powers[1:] = torch.exp2(-distances / decay_rate) if gamma is None else torch.pow(gamma, distances)
        distance = positions[None, :] - positions[:, None]
        kernel = powers[distance.clamp_min(0)].triu()
        carry_discounts = powers[1:].flip(0)
        carry = values.new_zeros((batch, 1))
        result = torch.empty_like(values)
        for end in range(length, 0, -width):
            start = max(0, end - width)
            size = end - start
            block = values[:, start:end] @ kernel[:size, :size].T
            block = block + carry * carry_discounts[-size:]
            result[:, start:end] = block
            carry = block[:, :1]
        return torch.where(active, result, 0.0)


def _lengths(rows: Sequence[torch.Tensor]) -> list[int]:
    if any(row.ndim != 1 for row in rows):
        raise ValueError("FIPO packed sequences must contain 1D tensors")
    return [row.numel() for row in rows]


def compute_discounted_future_kl_packed(
    per_token_kl: Sequence[torch.Tensor],
    loss_masks: Sequence[torch.Tensor],
    participation_masks: Sequence[torch.Tensor] | None = None,
    *,
    decay_rate: float = 32.0,
    gamma: float | None = None,
    chunk_size: int = 128,
) -> list[torch.Tensor]:
    """Pad ragged responses for one batched scan, then restore their exact lengths."""
    from torch.nn.utils.rnn import pad_sequence

    lengths = _lengths(per_token_kl)
    for masks in (loss_masks, participation_masks):
        if masks is not None and _lengths(masks) != lengths:
            raise ValueError("FIPO masks must match per-sample response lengths")
    if not lengths:
        return []
    future = compute_discounted_future_kl(
        pad_sequence(per_token_kl, batch_first=True),
        pad_sequence(loss_masks, batch_first=True),
        pad_sequence(participation_masks, batch_first=True) if participation_masks is not None else None,
        decay_rate=decay_rate,
        gamma=gamma,
        chunk_size=chunk_size,
    )
    return [row[:length] for row, length in zip(future, lengths, strict=True)]


def _participation(ppo_kl: torch.Tensor, config: FIPOConfig) -> torch.Tensor | None:
    if config.dual_clip_participation_mask and config.dual_clip is not None:
        return -ppo_kl.to(_compute_dtype(ppo_kl)) <= math.log(config.dual_clip)
    return None


def compute_fipo_influence(
    ppo_kl: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    config: FIPOConfig,
    *,
    future_kl: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute detached influence weights and active-token means.

    A packed vector has no intrinsic response boundaries. For such inputs the
    caller must scan full responses first and supply the corresponding local rows.
    """
    import torch

    ppo_kl = ppo_kl.detach()
    if ppo_kl.ndim not in (1, 2) or advantages.shape != ppo_kl.shape or response_mask.shape != ppo_kl.shape:
        raise ValueError("FIPO expects matching 1D or 2D ppo_kl, advantages and response_mask")
    if future_kl is None:
        if ppo_kl.ndim == 1:
            raise ValueError(
                "Packed 1D FIPO requires per-sequence boundaries or precomputed future_kl to avoid leakage"
            )
        future_kl = compute_discounted_future_kl(
            compute_per_token_kl(ppo_kl, config.kl_mode),
            response_mask,
            _participation(ppo_kl, config),
            decay_rate=config.decay_rate,
            gamma=config.gamma,
            chunk_size=config.chunk_size,
        )
    elif future_kl.shape != ppo_kl.shape:
        raise ValueError("FIPO future_kl must match ppo_kl")
    else:
        future_kl = future_kl.detach()

    active = response_mask > 0
    dtype = _compute_dtype(ppo_kl)
    target_max = min(torch.finfo(dtype).max, torch.finfo(ppo_kl.dtype).max)
    max_exp_input = min(config.max_future_kl, 0.5 * math.log(target_max))
    scaled = config.alpha * future_kl.to(dtype)
    raw_weight = scaled.clamp(-config.max_future_kl, max_exp_input).exp()
    clipped = torch.zeros_like(active)
    weight = raw_weight
    if config.clip_low is not None:
        clipped |= raw_weight < config.clip_low
        weight = weight.clamp_min(config.clip_low)
    if config.clip_high is not None:
        clipped |= raw_weight > config.clip_high
        weight = weight.clamp_max(config.clip_high)

    safety_triggered = torch.zeros_like(active)
    if config.safety_threshold is not None:
        safety_triggered = active & (advantages < 0) & (-ppo_kl.to(dtype) > math.log(config.safety_threshold))
        weight = torch.where(safety_triggered, weight.clamp(config.safety_min_weight, 1.0), weight)
    weight = torch.where(active, weight, 1.0).clamp_max(target_max).to(ppo_kl.dtype)

    count = active.float().sum()
    denom = count.clamp_min(1.0)
    has_active = count > 0

    def mean(values: torch.Tensor, default: float) -> torch.Tensor:
        total = torch.where(active, values, 0.0).float().sum()
        return torch.where(has_active, total / denom, default)

    return weight, {
        "fipo_future_kl_mean": mean(future_kl, 0.0),
        # An unclipped float64 weight can exceed even the float32 metric range.
        "fipo_influence_weight_mean": mean(weight, 1.0).clamp_max(torch.finfo(torch.float32).max),
        "fipo_safety_keep_ratio": mean(~safety_triggered, 1.0),
        "fipo_clipfrac": mean(clipped, 0.0),
    }


def compute_fipo_loss(
    *,
    ppo_kl: torch.Tensor,
    advantages: torch.Tensor,
    eps_clip: float,
    eps_clip_high: float,
    config: FIPOConfig,
    loss_masks: Sequence[torch.Tensor],
    full_ppo_kl: Sequence[torch.Tensor] | None = None,
    full_loss_masks: Sequence[torch.Tensor] | None = None,
    slice_to_local: Callable[[Sequence[torch.Tensor]], list[torch.Tensor]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Apply Eq. (7) to packed local tokens using each response's complete suffix.

    With context parallelism, the caller supplies gathered per-response KL and
    masks plus a layout-aware slicer. Only the local surrogate carries gradients.
    """
    import torch

    from relax.utils.training.ppo_utils import compute_policy_loss

    if ppo_kl.ndim != 1 or ppo_kl.shape != advantages.shape:
        raise ValueError("FIPO ppo_kl and advantages must be matching packed 1D tensors")
    lengths = _lengths(loss_masks)
    if sum(lengths) != ppo_kl.numel():
        raise ValueError("FIPO loss_masks must cover exactly the local ppo_kl tokens")
    with torch.no_grad():
        if full_ppo_kl is None and full_loss_masks is None and slice_to_local is None:
            scan_kl, scan_masks, scan_lengths = ppo_kl, loss_masks, lengths
        elif full_ppo_kl is not None and full_loss_masks is not None and slice_to_local is not None:
            scan_lengths = _lengths(full_ppo_kl)
            if len(scan_lengths) != len(lengths) or scan_lengths != _lengths(full_loss_masks):
                raise ValueError("FIPO gathered responses and masks must match per-sample boundaries")
            scan_kl = torch.cat(tuple(full_ppo_kl)) if scan_lengths else ppo_kl
            scan_masks = full_loss_masks
        else:
            raise ValueError("FIPO CP requires full_ppo_kl, full_loss_masks and slice_to_local together")

        participation = _participation(scan_kl, config)
        future = compute_discounted_future_kl_packed(
            compute_per_token_kl(scan_kl, config.kl_mode).split(scan_lengths),
            scan_masks,
            participation.split(scan_lengths) if participation is not None else None,
            decay_rate=config.decay_rate,
            gamma=config.gamma,
            chunk_size=config.chunk_size,
        )
        if slice_to_local is not None:
            future = slice_to_local(future)
            if _lengths(future) != lengths:
                raise ValueError("FIPO sliced future_kl lengths must match local loss_masks and ppo_kl")
        mask = torch.cat(tuple(loss_masks)) if lengths else torch.empty_like(ppo_kl)
        weight, metrics = compute_fipo_influence(
            ppo_kl, advantages, mask, config, future_kl=torch.cat(future) if lengths else ppo_kl
        )

    active = mask > 0
    dtype = _compute_dtype(ppo_kl)
    safe_ppo_kl = torch.where(active, ppo_kl, 0.0).to(dtype)
    safe_adv = torch.where(active, advantages.detach(), 0.0).to(dtype)
    # Avoid exp overflow even in a discarded PPO branch (zero times infinity
    # would otherwise contaminate the backward pass).
    margin = 1.0 - 2 * torch.finfo(dtype).eps
    max_log_ratio = math.log(torch.finfo(dtype).max) * margin
    safe_ppo_kl = safe_ppo_kl.clamp_min(-max_log_ratio)
    if config.dual_clip is None:
        # For negative advantages the unclipped loss and its gradient both
        # contain ratio * |A| * weight. Reserve space in the gradient dtype.
        log_limit = math.log(torch.finfo(ppo_kl.dtype).max) * margin
        log_scale = safe_adv.abs().clamp_min(torch.finfo(dtype).tiny).log() + weight.to(dtype).clamp_min(1.0).log()
        safe_ppo_kl = torch.where(safe_adv < 0, safe_ppo_kl.clamp_min(log_scale - log_limit), safe_ppo_kl)
    base, clipfrac = compute_policy_loss(safe_ppo_kl, safe_adv, eps_clip, eps_clip_high, eps_clip_c=config.dual_clip)
    loss = torch.where(active, weight.to(base.dtype) * base, 0.0)
    return loss, clipfrac, metrics
