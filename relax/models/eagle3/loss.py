# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""EAGLE-3 training-time-test (TTT) wrapper and distillation losses.

Sequence alignment follows the reference EAGLE-3 training convention:

- ``aux_hidden_states[t]`` and ``teacher_hidden_states[t]`` are captured at
  token position ``t``;
- before the TTT loop ``input_ids`` and the teacher hidden states are shifted
  left by one position, and the teacher is padded on the right by
  ``ttt_length`` slots so depth ``k`` supervises against ``teacher[t + k + 1]``;
- ``loss_mask`` is a token-level mask marking supervised target tokens. Depth
  ``k`` supervises token ``t + k + 2`` at draft position ``t``, so the mask is
  shifted by ``k + 2`` positions; this also keeps padded tail positions
  unsupervised.

Supported objectives are ``forward_kl`` (soft-target cross entropy),
``lk_alpha`` (``-log(acceptance_rate)``) and ``lk_lambda``
(``lambda * KL + (1 - lambda) * TV`` with a per-depth acceptance-rate schedule).
The TTT objective and LK formulations follow ASpec (Apache-2.0, derived from
TorchSpec, MIT).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from relax.models.eagle3.fused_loss import (
    fused_eagle3_loss_token_stats,
    is_fused_eagle3_loss_available,
)
from relax.models.eagle3.model import Eagle3DraftModel


_SUPPORTED_LOSS_TYPES = ("forward_kl", "lk_alpha", "lk_lambda")
_SUPPORTED_TARGET_CACHES = ("lazy", "logits")


def left_shift_sequences(tensor: torch.Tensor) -> torch.Tensor:
    """Shift a ``[batch, seq, ...]`` tensor left by one position, zero-filling the tail."""

    if tensor.shape[1] == 0:
        return tensor
    zeros = torch.zeros_like(tensor[:, -1:])
    return torch.cat((tensor[:, 1:], zeros), dim=1)


def _build_additive_attention_mask(
    attention_mask: torch.Tensor | None,
    seq_len: int,
    batch_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    neg_inf = torch.finfo(dtype).min
    causal = torch.full((seq_len, seq_len), neg_inf, dtype=dtype, device=device).triu(1)
    additive = causal[None, None, :, :]
    if attention_mask is None:
        return additive
    if attention_mask.shape != (batch_size, seq_len):
        raise ValueError(
            f"attention_mask shape {tuple(attention_mask.shape)} does not match batch/seq {(batch_size, seq_len)}"
        )
    valid = attention_mask.to(device=device, dtype=torch.bool)
    additive = additive.expand(batch_size, 1, seq_len, seq_len)
    return additive.masked_fill(~valid[:, None, None, :], neg_inf)


def _rms_norm_for_loss(hidden_states: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    hidden_f32 = hidden_states.to(torch.float32)
    variance = hidden_f32.pow(2).mean(-1, keepdim=True)
    rstd = torch.rsqrt(variance + eps)
    return (hidden_f32 * rstd).to(hidden_states.dtype) * weight


def _select_target_argmax(
    target_argmax: torch.Tensor | None,
    mask: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor | None:
    if target_argmax is None:
        return None
    target_argmax = target_argmax.to(device=mask.device)
    if target_argmax.shape == mask.shape:
        return target_argmax.reshape(-1).index_select(0, valid)
    if target_argmax.numel() == valid.numel():
        return target_argmax.reshape(-1)
    if target_argmax.shape[0] == mask.numel():
        return target_argmax.reshape(-1).index_select(0, valid)
    raise ValueError(
        f"target_argmax shape {tuple(target_argmax.shape)} does not match mask shape {tuple(mask.shape)} "
        f"or {valid.numel()} valid positions"
    )


def _fused_loss_token_stats(
    hidden_states: torch.Tensor,
    mask: torch.Tensor,
    valid: torch.Tensor,
    *,
    norm_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
    norm_eps: float,
    loss_type: str,
    lk_eta: float,
    teacher_hidden_states: torch.Tensor | None,
    target_logits: torch.Tensor | None,
    target_log_probs: torch.Tensor | None,
    target_lm_head_weight: torch.Tensor | None,
    target_argmax: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    selected_hidden = hidden_states.reshape(-1, hidden_states.shape[-1]).index_select(0, valid)
    norm_hidden = _rms_norm_for_loss(selected_hidden, norm_weight, norm_eps)
    draft_logits = F.linear(norm_hidden, lm_head_weight.to(norm_hidden.dtype))
    mask_shape = tuple(mask.shape)
    if target_log_probs is not None:
        if target_log_probs.ndim == 3 and target_log_probs.shape[:2] == mask_shape:
            target, valid_idx, indexed = target_log_probs, valid, True
        elif target_log_probs.ndim == 2 and target_log_probs.shape[0] == mask.numel():
            target, valid_idx, indexed = target_log_probs, valid, True
        elif target_log_probs.ndim == 2 and target_log_probs.shape[0] == valid.numel():
            target, valid_idx, indexed = target_log_probs, None, False
        else:
            target = target_log_probs.reshape(-1, target_log_probs.shape[-1]).index_select(0, valid)
            valid_idx, indexed = None, False
        targmax = _select_target_argmax(target_argmax, mask, valid)
        return fused_eagle3_loss_token_stats(
            draft_logits,
            target.detach(),
            loss_type=loss_type,
            lk_eta=lk_eta,
            valid_idx=valid_idx,
            target_argmax=targmax,
            mask_shape=mask_shape if indexed else None,
            target_is_logprobs=True,
        )
    if target_logits is None:
        assert teacher_hidden_states is not None
        assert target_lm_head_weight is not None
        teacher_flat = teacher_hidden_states.reshape(-1, teacher_hidden_states.shape[-1]).index_select(0, valid)
        with torch.no_grad():
            target = F.linear(teacher_flat, target_lm_head_weight.to(teacher_flat.dtype)).detach()
        return fused_eagle3_loss_token_stats(
            draft_logits,
            target,
            loss_type=loss_type,
            lk_eta=lk_eta,
            target_argmax=None,
        )
    if target_logits.ndim == 3 and target_logits.shape[:2] == mask_shape:
        target, valid_idx, indexed = target_logits, valid, True
    elif target_logits.ndim == 2 and target_logits.shape[0] == mask.numel():
        target, valid_idx, indexed = target_logits, valid, True
    elif target_logits.ndim == 2 and target_logits.shape[0] == valid.numel():
        target, valid_idx, indexed = target_logits, None, False
    else:
        target = target_logits.reshape(-1, target_logits.shape[-1]).index_select(0, valid)
        valid_idx, indexed = None, False
    targmax = _select_target_argmax(target_argmax, mask, valid)
    return fused_eagle3_loss_token_stats(
        draft_logits,
        target.detach(),
        loss_type=loss_type,
        lk_eta=lk_eta,
        valid_idx=valid_idx,
        target_argmax=targmax,
        mask_shape=mask_shape if indexed else None,
        target_is_logprobs=False,
    )


def loss_token_stats(
    hidden_states: torch.Tensor,
    mask: torch.Tensor,
    *,
    norm_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
    norm_eps: float,
    loss_type: str = "forward_kl",
    lk_eta: float = 3.0,
    teacher_hidden_states: torch.Tensor | None = None,
    target_logits: torch.Tensor | None = None,
    target_log_probs: torch.Tensor | None = None,
    target_lm_head_weight: torch.Tensor | None = None,
    target_argmax: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(loss_sum, correct_sum, count, alpha_sum)`` for one TTT depth.

    Exactly one of ``target_logits`` (cached teacher logits), ``target_log_probs``
    (precomputed teacher log-probabilities) or ``teacher_hidden_states`` +
    ``target_lm_head_weight`` must be provided. ``alpha_sum`` is the
    acceptance-rate numerator for LK losses and a detached zero for
    ``forward_kl``. On CUDA the Triton fused kernel consumes the pending
    target tensors; the eager implementation stays as the CPU reference.
    """

    if loss_type not in _SUPPORTED_LOSS_TYPES:
        raise ValueError(f"Unknown EAGLE3 loss_type={loss_type!r}; expected one of {list(_SUPPORTED_LOSS_TYPES)}")
    if not math.isfinite(lk_eta) or lk_eta <= 0:
        raise ValueError(f"lk_eta must be finite and positive, got {lk_eta!r}")
    if hidden_states.shape[:2] != mask.shape:
        raise ValueError(
            f"hidden_states shape {tuple(hidden_states.shape)} does not match mask shape {tuple(mask.shape)}"
        )
    has_teacher = teacher_hidden_states is not None
    has_logits = target_logits is not None
    has_log_probs = target_log_probs is not None
    if int(has_teacher) + int(has_logits) + int(has_log_probs) != 1:
        raise ValueError("Provide exactly one of teacher_hidden_states, target_logits or target_log_probs")
    if has_teacher and target_lm_head_weight is None:
        raise ValueError("target_lm_head_weight is required with teacher_hidden_states")

    valid = mask.reshape(-1).bool().nonzero(as_tuple=True)[0]
    if valid.numel() == 0:
        zero = hidden_states.sum() * 0.0
        detached = zero.detach()
        return zero, detached, detached, detached

    target_tensor = target_logits if has_logits else target_log_probs
    if has_teacher:
        target_tensor = teacher_hidden_states
    can_fuse = is_fused_eagle3_loss_available(
        hidden_states,
        norm_weight,
        lm_head_weight,
        target_tensor,
        target_lm_head_weight if has_teacher else None,
    )
    if can_fuse:
        return _fused_loss_token_stats(
            hidden_states,
            mask,
            valid,
            norm_weight=norm_weight,
            lm_head_weight=lm_head_weight,
            norm_eps=norm_eps,
            loss_type=loss_type,
            lk_eta=lk_eta,
            teacher_hidden_states=teacher_hidden_states,
            target_logits=target_logits,
            target_log_probs=target_log_probs,
            target_lm_head_weight=target_lm_head_weight,
            target_argmax=target_argmax,
        )

    selected_hidden = hidden_states.reshape(-1, hidden_states.shape[-1]).index_select(0, valid)
    if has_log_probs:
        target_log_probs_f32 = (
            target_log_probs.reshape(-1, target_log_probs.shape[-1]).index_select(0, valid).detach().to(torch.float32)
        )
        target_probs = torch.exp(target_log_probs_f32)
        target_argmax_vals = _select_target_argmax(target_argmax, mask, valid)
        if target_argmax_vals is None:
            target_argmax_vals = target_log_probs_f32.argmax(dim=-1)
    else:
        if has_logits:
            target_logits_flat = target_logits.reshape(-1, target_logits.shape[-1]).index_select(0, valid).detach()
        else:
            teacher_flat = teacher_hidden_states.reshape(-1, teacher_hidden_states.shape[-1]).index_select(0, valid)
            target_logits_flat = F.linear(teacher_flat, target_lm_head_weight.to(teacher_flat.dtype)).detach()
        target_logits_f32 = target_logits_flat.to(torch.float32)
        target_log_probs_f32 = target_logits_f32 - torch.logsumexp(target_logits_f32, dim=-1, keepdim=True)
        target_probs = torch.exp(target_log_probs_f32)
        target_argmax_vals = target_logits_f32.argmax(dim=-1)

    norm_hidden = _rms_norm_for_loss(selected_hidden, norm_weight, norm_eps)
    draft_logits = F.linear(norm_hidden, lm_head_weight.to(norm_hidden.dtype)).to(torch.float32)
    correct = (draft_logits.argmax(dim=-1) == target_argmax_vals).to(torch.float32)
    count_tensor = torch.ones(draft_logits.shape[0], dtype=torch.float32, device=draft_logits.device)
    count_sum = count_tensor.sum()

    if loss_type == "forward_kl":
        token_loss = torch.logsumexp(draft_logits, dim=-1) - (target_probs * draft_logits).sum(dim=-1)
        alpha_sum = count_sum.new_zeros(())
    elif loss_type == "lk_alpha":
        draft_probs = torch.softmax(draft_logits, dim=-1)
        alpha = torch.min(target_probs, draft_probs).sum(dim=-1)
        token_loss = -torch.log(alpha.clamp_min(1e-8))
        alpha_sum = alpha.sum()
    else:
        draft_probs = torch.softmax(draft_logits, dim=-1)
        log_draft_probs = F.log_softmax(draft_logits, dim=-1)
        alpha = torch.min(target_probs, draft_probs).sum(dim=-1)
        mean_alpha = alpha.detach().mean()
        lam = torch.exp(-lk_eta * mean_alpha)
        if has_log_probs:
            kl = torch.where(
                target_probs > 0,
                target_probs * (target_log_probs_f32 - log_draft_probs),
                torch.zeros_like(target_probs),
            ).sum(dim=-1)
        else:
            kl = F.kl_div(log_draft_probs, target_probs, reduction="none").sum(dim=-1)
        tv = 0.5 * (target_probs - draft_probs).abs().sum(dim=-1)
        token_loss = lam * kl + (1.0 - lam) * tv
        alpha_sum = alpha.sum()
    return token_loss.sum(), correct.sum(), count_sum, alpha_sum


def forward_kl_token_stats(
    hidden_states: torch.Tensor,
    mask: torch.Tensor,
    *,
    norm_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
    norm_eps: float,
    teacher_hidden_states: torch.Tensor | None = None,
    target_logits: torch.Tensor | None = None,
    target_lm_head_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(loss_sum, correct_sum, count)`` for forward-KL distillation."""

    loss_sum, correct_sum, count_sum, _ = loss_token_stats(
        hidden_states,
        mask,
        norm_weight=norm_weight,
        lm_head_weight=lm_head_weight,
        norm_eps=norm_eps,
        loss_type="forward_kl",
        teacher_hidden_states=teacher_hidden_states,
        target_logits=target_logits,
        target_lm_head_weight=target_lm_head_weight,
    )
    return loss_sum, correct_sum, count_sum


class Eagle3TTTModel(nn.Module):
    """Wraps a draft model with the recurrent EAGLE-3 training objective."""

    def __init__(
        self,
        draft_model: Eagle3DraftModel,
        *,
        ttt_length: int = 3,
        ploss_weights: Sequence[float] | None = None,
        loss_type: str = "forward_kl",
        target_cache: str = "logits",
        lk_eta: float = 3.0,
    ) -> None:
        super().__init__()
        if ttt_length < 1:
            raise ValueError(f"ttt_length must be >= 1, got {ttt_length}")
        weights = (
            tuple(0.8**index for index in range(ttt_length))
            if ploss_weights is None
            else tuple(float(weight) for weight in ploss_weights)
        )
        if len(weights) != ttt_length:
            raise ValueError(f"Expected {ttt_length} ploss_weights, got {len(weights)}")
        if any(not math.isfinite(weight) or weight <= 0 for weight in weights):
            raise ValueError(f"ploss_weights must be finite and positive, got {weights!r}")
        if loss_type not in _SUPPORTED_LOSS_TYPES:
            raise ValueError(f"Unknown EAGLE3 loss_type={loss_type!r}; expected one of {list(_SUPPORTED_LOSS_TYPES)}")
        if not math.isfinite(lk_eta) or lk_eta <= 0:
            raise ValueError(f"lk_eta must be finite and positive, got {lk_eta!r}")
        if target_cache not in _SUPPORTED_TARGET_CACHES:
            raise ValueError(
                f"Unknown eagle3 target_cache={target_cache!r}; expected one of {list(_SUPPORTED_TARGET_CACHES)}"
            )
        self.draft_model = draft_model
        self.ttt_length = ttt_length
        self.ploss_weights = weights
        self.loss_type = loss_type
        self.target_cache = target_cache
        self.lk_eta = float(lk_eta)

    def forward(
        self,
        input_ids: torch.Tensor,
        aux_hidden_states: torch.Tensor,
        teacher_hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        target_lm_head_weight: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, object]:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be [batch, seq], got {tuple(input_ids.shape)}")
        batch_size, seq_len = input_ids.shape
        if aux_hidden_states.shape[:2] != (batch_size, seq_len):
            raise ValueError(
                f"aux_hidden_states shape {tuple(aux_hidden_states.shape)} does not match {(batch_size, seq_len, '...')}"
            )
        if teacher_hidden_states.shape[:2] != (batch_size, seq_len):
            raise ValueError(
                "teacher_hidden_states shape "
                f"{tuple(teacher_hidden_states.shape)} does not match {(batch_size, seq_len, '...')}"
            )
        if loss_mask.shape != (batch_size, seq_len):
            raise ValueError(f"loss_mask shape {tuple(loss_mask.shape)} does not match {(batch_size, seq_len)}")
        config = self.draft_model.config
        if aux_hidden_states.shape[-1] != self.draft_model.fc.in_features:
            raise ValueError(
                f"aux_hidden_states last dim {aux_hidden_states.shape[-1]} != expected {self.draft_model.fc.in_features}"
            )
        if teacher_hidden_states.shape[-1] != config.target_hidden_size:
            raise ValueError(
                f"teacher_hidden_states last dim {teacher_hidden_states.shape[-1]} != target hidden size "
                f"{config.target_hidden_size}"
            )
        expected_head = (config.vocab_size, config.target_hidden_size)
        if tuple(target_lm_head_weight.shape) != expected_head:
            raise ValueError(f"target_lm_head_weight shape {tuple(target_lm_head_weight.shape)} != {expected_head}")
        if seq_len + self.ttt_length - 1 > config.max_position_embeddings:
            raise ValueError(
                f"seq_len={seq_len} with ttt_length={self.ttt_length} exceeds "
                f"max_position_embeddings={config.max_position_embeddings}"
            )

        compute_dtype = next(self.draft_model.parameters()).dtype
        device = input_ids.device
        teacher_hidden = teacher_hidden_states.to(dtype=compute_dtype)
        target_head = target_lm_head_weight.detach()

        step_ids = left_shift_sequences(input_ids)
        teacher_padded = F.pad(left_shift_sequences(teacher_hidden), (0, 0, 0, self.ttt_length))
        hidden_states = self.draft_model.project_hidden_states(aux_hidden_states.to(compute_dtype))
        additive_mask = _build_additive_attention_mask(
            attention_mask,
            seq_len,
            batch_size,
            hidden_states.dtype,
            device,
        )
        valid_token_mask: torch.Tensor | None = None
        if attention_mask is None:
            position_ids = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0)
        else:
            valid_token_mask = attention_mask.to(device=device, dtype=torch.bool)
            position_ids = (valid_token_mask.long().cumsum(dim=1) - 1).clamp_min(0)
        norm_weight, lm_head_weight, norm_eps = self.draft_model.get_lm_head_params()

        target_logits_padded: torch.Tensor | None = None
        target_log_probs_padded: torch.Tensor | None = None
        target_argmax_padded: torch.Tensor | None = None
        if self.target_cache == "logits":
            with torch.no_grad():
                target_logits_padded = F.linear(teacher_padded, target_head.to(compute_dtype))
                if is_fused_eagle3_loss_available(
                    teacher_padded, target_head, hidden_states, norm_weight, lm_head_weight
                ):
                    target_log_probs_padded = F.log_softmax(target_logits_padded.float(), dim=-1)
                    target_argmax_padded = target_logits_padded.argmax(dim=-1)
                    target_logits_padded = None

        if valid_token_mask is None:
            step_mask = left_shift_sequences(left_shift_sequences(loss_mask))
            valid_float: torch.Tensor | None = None
            shifted_loss: torch.Tensor | None = None
            shifted_valid: torch.Tensor | None = None
        else:
            valid_float = valid_token_mask.to(dtype=loss_mask.dtype)
            shifted_loss = left_shift_sequences(left_shift_sequences(loss_mask))
            shifted_valid = left_shift_sequences(left_shift_sequences(valid_float))
            step_mask = shifted_loss * valid_float * shifted_valid
        cache_keys: torch.Tensor | None = None
        cache_values: torch.Tensor | None = None
        plosses: list[torch.Tensor] = []
        depth_acc: list[torch.Tensor] = []
        depth_counts: list[torch.Tensor] = []
        depth_alpha: list[torch.Tensor] = []
        for depth in range(self.ttt_length):
            input_embeds = self.draft_model.embed_input_ids(step_ids).to(hidden_states.dtype)
            hidden_out, cache_keys, cache_values = self.draft_model.backbone(
                input_embeds=input_embeds,
                hidden_states=hidden_states,
                position_ids=position_ids,
                attention_mask=additive_mask,
                cache_keys=cache_keys,
                cache_values=cache_values,
            )
            common = {
                "norm_weight": norm_weight,
                "lm_head_weight": lm_head_weight,
                "norm_eps": norm_eps,
                "loss_type": self.loss_type,
                "lk_eta": self.lk_eta,
            }
            if target_log_probs_padded is not None:
                loss_sum, correct_sum, count, alpha_sum = loss_token_stats(
                    hidden_out,
                    step_mask,
                    target_log_probs=target_log_probs_padded[:, depth : depth + seq_len, :],
                    target_argmax=target_argmax_padded[:, depth : depth + seq_len],
                    **common,
                )
            elif target_logits_padded is not None:
                loss_sum, correct_sum, count, alpha_sum = loss_token_stats(
                    hidden_out,
                    step_mask,
                    target_logits=target_logits_padded[:, depth : depth + seq_len, :],
                    **common,
                )
            else:
                loss_sum, correct_sum, count, alpha_sum = loss_token_stats(
                    hidden_out,
                    step_mask,
                    teacher_hidden_states=teacher_padded[:, depth : depth + seq_len, :],
                    target_lm_head_weight=target_head,
                    **common,
                )
            denominator = count.clamp_min(1.0)
            plosses.append(loss_sum / denominator)
            depth_acc.append(correct_sum.detach() / denominator)
            depth_counts.append(count.detach())
            depth_alpha.append(alpha_sum.detach() / denominator)
            hidden_states = self.draft_model.next_depth_hidden(hidden_out)
            if depth < self.ttt_length - 1:
                step_ids = left_shift_sequences(step_ids)
                if valid_token_mask is None:
                    step_mask = left_shift_sequences(step_mask)
                else:
                    shifted_loss = left_shift_sequences(shifted_loss)
                    shifted_valid = left_shift_sequences(shifted_valid)
                    step_mask = shifted_loss * valid_float * shifted_valid

        weighted_loss = sum(weight * loss for weight, loss in zip(self.ploss_weights, plosses, strict=True))
        return {
            "loss": weighted_loss,
            "plosses": plosses,
            "ploss_weights": self.ploss_weights,
            "acc": torch.stack(depth_acc),
            "counts": torch.stack(depth_counts),
            "alpha": torch.stack(depth_alpha),
        }
