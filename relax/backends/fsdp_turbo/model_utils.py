# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Model and loss helpers for HF models wrapped by FSDPTurbo.

GRPO shares Relax's text policy clipping; SFT mirrors Megatron's masked NLL.
With Ulysses CP, callers feed complete batches while model forwards return
local sequence shards, and SFT statistics are reduced over the CP group.
"""

from __future__ import annotations

import json
import math
import os
import re
import types
from contextlib import ExitStack
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
import torch.nn.functional

from relax.backends.fsdp_turbo.models.glm5_next import build_glm5_next_turbo, glm5_next_token_nll, is_glm5_next
from relax.backends.fsdp_turbo.router_precision import enable_qwen4_router_fp32
from relax.backends.fsdp_turbo.sft_options import SFTModelOptions, get_sft_model_options, set_sft_model_options
from relax.backends.fsdp_turbo.turbo_config_utils import validate_sft_kv_cp, validate_turbo_config
from relax.engine.sft.runtime import is_sft_mode
from relax.utils.device import make_current_torch_device
from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger
from relax.utils.misc import load_function
from relax.utils.training.ppo_utils import compute_policy_loss, vanilla_tis_function


if TYPE_CHECKING:
    from argparse import Namespace
    from collections.abc import Callable, Mapping, Sequence


logger = get_logger(__name__)


def resolve_auto_model_class(hf_config):
    """Pick the transformers auto class from the checkpoint architecture."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    architecture = (getattr(hf_config, "architectures", None) or [""])[0]
    if any(tag in architecture for tag in ("ForConditionalGeneration", "ForImageTextToText", "ForVision2Seq")):
        return AutoModelForImageTextToText
    return AutoModelForCausalLM


def load_hf_model(model_path: str, torch_dtype: torch.dtype):
    """Load the HF training model for FSDPTurbo wrapping."""
    from transformers import AutoConfig

    hf_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    auto_cls = resolve_auto_model_class(hf_config)
    logger.info(f"Loading training model from {model_path} via {auto_cls.__name__} ({torch_dtype})")
    return auto_cls.from_pretrained(model_path, dtype=torch_dtype, trust_remote_code=True)


def _local_shard_size_and_offset(placement, *args):
    method = getattr(placement, "local_shard_size_and_offset", None)
    if method is None:
        method = placement._local_shard_size_and_offset
    return method(*args)


def _pad_batch(
    tokens: Sequence[torch.Tensor],
    device: torch.device,
    pad_id_token: int | None = None,
    *,
    pad_multiple: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad tokens with ``pad_id_token``, using zero when it is
    omitted."""
    max_len = max(int(t.numel()) for t in tokens)
    max_len += -max_len % pad_multiple
    input_ids = torch.full(
        (len(tokens), max_len), 0 if pad_id_token is None else pad_id_token, dtype=torch.long, device=device
    )
    attention_mask = torch.zeros(len(tokens), max_len, dtype=torch.long, device=device)
    for row, tensor in enumerate(tokens):
        length = int(tensor.numel())
        input_ids[row, :length] = tensor.to(device=device, dtype=torch.long)
        attention_mask[row, :length] = 1
    return input_ids, attention_mask


_NLL_CHUNK_ROWS = 1024  # ~0.95 GiB per FP32 tensor at the Qwen 248k vocabulary.


def _fp32_token_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Recompute FP32 CE intermediates in backward instead of retaining a full
    FP32 vocabulary."""
    from torch.utils.checkpoint import checkpoint

    def compute(chunk_logits: torch.Tensor, chunk_targets: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=chunk_logits.device.type, enabled=False):
            return torch.nn.functional.cross_entropy(
                chunk_logits.float() / temperature, chunk_targets, reduction="none", ignore_index=-100
            )

    if torch.is_grad_enabled() and logits.requires_grad:
        return checkpoint(compute, logits, targets, use_reentrant=False, preserve_rng_state=False)
    return compute(logits, targets)


def _ulysses_cp_context() -> tuple[Any, int, int]:
    """Return ``(group, rank, size)``, or ``(None, 0, 1)`` when CP is
    unavailable.

    The lazy import keeps tests and driver processes free of FSDPTurbo.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return None, 0, 1
    try:
        from fsdp_turbo.distributed.context_parallel.ulysses.utils import get_ulysses_context
    except ImportError:
        return None, 0, 1
    return get_ulysses_context()


def _cp_local_mask(mask: torch.Tensor, group, local_positions: int) -> torch.Tensor:
    """Pad and contiguously shard a full supervised mask like the model's
    sequence."""
    from fsdp_turbo.distributed.context_parallel.batch import (
        pad_tensor_to_group,
        split_tensor_to_group,
    )

    padded_len = local_positions * dist.get_world_size(group)
    if mask.numel() < padded_len:
        mask = torch.nn.functional.pad(mask, (0, padded_len - mask.numel()), value=0.0)
    return split_tensor_to_group(pad_tensor_to_group(mask, group, dim=0, pad_value=0.0), group, dim=0)


def _cp_shard_targets(targets: torch.Tensor, group, local_positions: int) -> torch.Tensor:
    """Pad global next-token targets to the model's sequence length, then
    shard."""
    from fsdp_turbo.distributed.context_parallel.batch import split_tensor_to_group

    padded_length = local_positions * dist.get_world_size(group)
    if targets.size(1) > padded_length:
        raise ValueError(
            f"CP logits cover {padded_length} global positions, fewer than the {targets.size(1)} target positions."
        )
    targets = torch.nn.functional.pad(targets, (0, padded_length - targets.size(1)), value=-100)
    return split_tensor_to_group(targets, group, dim=1)


def _gather_fragments(local_flat: torch.Tensor, sizes_per_rank: list[list[int]], group) -> list[torch.Tensor]:
    """All-gather per-rank flat response fragments across the CP group.

    ``sizes_per_rank[r]`` lists rank ``r``'s per-document fragment lengths;
    every rank computes the same list locally from the shared batch geometry,
    so no size exchange is needed. Returns the unpadded flat fragment of each
    rank, in rank order; callers re-split with ``sizes_per_rank[r]``.

    Uses ``torch.distributed.nn.functional.all_gather`` — the same
    torch.distributed.nn autograd family the SFT ulysses all-to-all relies on
    (validated on NPU/HCCL with ulysses_parallel_size>1). Its backward
    reduce-scatters (SUMs) every CP replica's loss-copy gradient per fragment,
    which is exactly the undivided full-loss gradient the CP=1 path produces.
    ``torch.distributed._functional_collectives.all_gather_tensor_autograd``
    was tried first but its autograd registration is missing on the training
    image's torch/torch_npu build: the gathered tensors come back detached,
    which trips the no-grad diagnostics in ``grpo_microbatch_loss``.
    """
    from torch.distributed.nn.functional import all_gather

    world_size = len(sizes_per_rank)
    if world_size == 1:
        return [local_flat]
    totals = [sum(sizes) for sizes in sizes_per_rank]
    max_size = max(totals)
    if max_size == 0:
        # All ranks can skip the empty gather while keeping local backward attached.
        return [local_flat] * world_size
    padded = local_flat
    if local_flat.numel() < max_size:
        padded = torch.nn.functional.pad(local_flat, (0, max_size - local_flat.numel()))
    gathered = all_gather(padded.contiguous(), group=group)
    return [tensor[:total] for tensor, total in zip(gathered, totals)]


def _padded_response_log_probs(
    token_log_probs: torch.Tensor,
    microbatch: Sequence[int],
    rollout_data: Mapping[str, Any],
    group,
    cp_rank: int,
    cp_size: int,
    position_entropy: torch.Tensor | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None]:
    """Per-sample response log-probs from a padded, possibly CP-sharded row.

    CP=1 keeps the plain ``_slice_response_log_probs`` views. With Ulysses CP
    the forward returns the local ``[B, L]`` shard of each row padded to
    ``L * cp_size``; rank ``r`` holds global positions
    ``[r * L, (r + 1) * L)``. Each sample's response frame is intersected with
    that window, fragments are gathered across the group (differentiably) and
    concatenated back into the complete per-sample log-probs, so callers stay
    CP-unaware.

    ``position_entropy`` (matching ``token_log_probs``' layout) is sliced with
    the identical frames and returned as the second element; ``None`` passes
    through as ``None``.
    """
    total_lengths = rollout_data["total_lengths"]
    response_lengths = rollout_data["response_lengths"]
    if cp_size > 1 and torch.is_grad_enabled() and not token_log_probs.requires_grad:
        # CP=1 tolerates detached eval forwards (long-standing contract); under
        # CP the fragments must carry the graph or the collective silently
        # drops every gradient.
        raise RuntimeError(
            "RL forward returned token log-probs without an autograd graph. The "
            "fsdp_turbo fused-CE output must stay attached; SFT with "
            "ulysses_parallel_size>1 backprops through the same head."
        )
    if cp_size == 1:
        log_probs = [
            _slice_response_log_probs(token_log_probs, row, int(total_lengths[i]), int(response_lengths[i]))
            for row, i in enumerate(microbatch)
        ]
        entropies = (
            [
                _slice_response_log_probs(position_entropy, row, int(total_lengths[i]), int(response_lengths[i]))
                for row, i in enumerate(microbatch)
            ]
            if position_entropy is not None
            else None
        )
        return log_probs, entropies
    local_width = token_log_probs.size(1)
    frames = []
    for sample_index in microbatch:
        total_length = int(total_lengths[sample_index])
        response_length = int(response_lengths[sample_index])
        start = total_length - response_length
        frames.append((start - 1, total_length - 1) if start >= 1 and response_length >= 1 else None)
    sizes_per_rank = []
    for shard_rank in range(cp_size):
        low, high = shard_rank * local_width, (shard_rank + 1) * local_width
        sizes_per_rank.append(
            [0 if frame is None else max(0, min(frame[1], high) - max(frame[0], low)) for frame in frames]
        )
    low, high = cp_rank * local_width, (cp_rank + 1) * local_width
    fragments = []
    entropy_fragments = [] if position_entropy is not None else None
    for row, frame in enumerate(frames):
        # Empty intersections take a zero-length slice of the forward output:
        # it stays attached through SliceBackward — a detached torch.empty(0)
        # would make the autograd collective drop the whole group's graph —
        # and routes no gradient; under no_grad it is naturally detached.
        if frame is None or min(frame[1], high) <= max(frame[0], low):
            fragments.append(token_log_probs[row, :0])
            if entropy_fragments is not None:
                entropy_fragments.append(torch.empty(0, dtype=torch.float32, device=position_entropy.device))
            continue
        begin, end = max(frame[0], low), min(frame[1], high)
        fragments.append(token_log_probs[row, begin - low : end - low])
        if entropy_fragments is not None:
            entropy_fragments.append(position_entropy[row, begin - low : end - low].detach())
    local_flat = torch.cat(fragments)
    gathered = _gather_fragments(local_flat, sizes_per_rank, group)
    log_probs = [
        torch.cat([gathered[shard].split(sizes_per_rank[shard])[row] for shard in range(cp_size)])
        for row in range(len(microbatch))
    ]
    if entropy_fragments is None:
        return log_probs, None
    with torch.no_grad():
        gathered_entropy = _gather_fragments(torch.cat(entropy_fragments), sizes_per_rank, group)
    entropies = [
        torch.cat([gathered_entropy[shard].split(sizes_per_rank[shard])[row] for shard in range(cp_size)])
        for row in range(len(microbatch))
    ]
    return log_probs, entropies


# Active only around RL loss forwards that request the entropy metric
# (--use-rollout-entropy); the LM-head wrapper below captures into it.
_entropy_capture: ContextVar[dict | None] = ContextVar("relax_token_entropy_capture", default=None)

_ENTROPY_CHUNK_ROWS = 256  # bounded [rows, vocab] fp32 temporaries per entropy chunk


def _logits_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Row entropy (nats) of fp32 logits: ``logZ - sum_v p_v * logit_v``."""
    log_z = torch.logsumexp(logits, dim=-1)
    probs = (logits - log_z.unsqueeze(-1)).exp()
    return log_z - (probs * logits).sum(dim=-1)


def _flat_logits_entropy(flat_logits: torch.Tensor, flat_targets: torch.Tensor, temperature: float) -> torch.Tensor:
    """Per-row entropy over supervised rows, zero elsewhere (monitoring
    only)."""
    supervised = flat_targets.ne(-100).nonzero().squeeze(-1)
    entropy = torch.zeros(flat_targets.numel(), dtype=torch.float32, device=flat_logits.device)
    with torch.no_grad():
        for start in range(0, supervised.numel(), _ENTROPY_CHUNK_ROWS):
            selected = supervised[start : start + _ENTROPY_CHUNK_ROWS]
            logits = flat_logits[selected].float()
            if temperature != 1.0:
                logits = logits / temperature
            entropy[selected] = _logits_entropy(logits)
    return entropy


def _chunk_position_entropy(
    head_forward: Callable[..., torch.Tensor],
    hidden_states: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Per-position policy entropy (nats) via the chunked head's logits mode.

    ``head_forward`` is the *bound* ``head.forward`` saved by
    ``install_entropy_head_capture``, deliberately not the module itself:
    calling ``head(...)`` would re-enter ``nn.Module.__call__`` and, with a
    separately ``fully_shard``-wrapped ``lm_head`` (chunk-loss configs),
    re-run the FSDP2 pre/post forward hooks per entropy chunk — each chunk
    would reshard the weight, the next chunk would re-gather it, and ranks
    with different padded lengths would issue different numbers of
    collectives, deadlocking the step. The bound call reuses the weight the
    outer (hook-owned) forward already unsharded.

    A no-grad extra projection over supervised rows only; zeros elsewhere.
    Shaped like the head's NLL output so response slicing reuses the exact log-
    prob frames.
    """
    flat_hidden = hidden_states[:, : targets.size(1)].reshape(-1, hidden_states.size(-1))
    flat_targets = targets.reshape(-1)
    supervised = flat_targets.ne(-100).nonzero().squeeze(-1)
    entropy = torch.zeros(flat_targets.numel(), dtype=torch.float32, device=flat_hidden.device)
    with torch.no_grad():
        for start in range(0, supervised.numel(), _ENTROPY_CHUNK_ROWS):
            selected = supervised[start : start + _ENTROPY_CHUNK_ROWS]
            logits = head_forward(flat_hidden[selected]).float()
            if temperature != 1.0:
                logits = logits / temperature
            entropy[selected] = _logits_entropy(logits)
    return entropy.reshape(targets.shape)


def install_entropy_head_capture(model: torch.nn.Module) -> None:
    """Bind the chunked LM head to also stash per-position token entropy.

    The wrapper fires only while :data:`_entropy_capture` is active (RL loss
    forwards with ``--use-rollout-entropy``), keeps the first head call's
    entropy (the main head always runs before the MTP head), and passes the
    fused NLL output through unchanged. Idempotent per model. A failing entropy
    computation propagates the original exception and stack — a monitoring
    metric must not mask the real error (e.g. an OOM) behind a generic one.
    """
    head = getattr(model, "lm_head", None)
    if head is None:
        logger.warning("use_rollout_entropy: model has no lm_head attribute; entropy metric unavailable")
        return
    if getattr(head, "_relax_entropy_capture", False):
        return
    original = head.forward

    def forward_with_entropy_capture(hidden_states, *args, **kwargs):
        output = original(hidden_states, *args, **kwargs)
        capture = _entropy_capture.get()
        targets = kwargs.get("targets")
        if capture is not None and capture.get("entropy") is None and targets is not None:
            capture["entropy"] = _chunk_position_entropy(
                original, hidden_states, targets, temperature=float(kwargs.get("temperature", 1.0) or 1.0)
            )
        return output

    head.forward = forward_with_entropy_capture
    head._relax_entropy_capture = True


def _forward_token_nll(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    temperature: float = 1.0,
    *,
    sft_targets: torch.Tensor | None = None,
    entropy_stash: dict | None = None,
    **model_kwargs,
) -> torch.Tensor:
    """Return next-token NLL as fp32 ``[B, T-1]`` using chunked fused CE.

    Chunking avoids retaining full ``[positions, vocab]`` fp32 intermediates.
    With Ulysses CP, shift targets on the complete sequence before applying the
    model's contiguous shard exactly once. ``entropy_stash`` (RL
    ``--use-rollout-entropy``) receives the matching per-position policy
    entropy: computed from the materialized logits here, or captured from the
    chunked LM head wrapper on the fused path.
    """
    _ensure_mm_token_type_ids(model, input_ids, model_kwargs)
    # Route labels only to MTP; the main head uses the chunked NLL below.
    labels = model_kwargs.pop("labels", None)
    mtp_loss_mask = model_kwargs.pop("mtp_loss_mask", None)
    forward_kwargs = {"use_cache": False, **model_kwargs}
    if sft_targets is not None and temperature != 1.0:
        forward_kwargs["sft_temperature"] = temperature
    if sft_targets is not None:
        if labels is not None:
            forward_kwargs["labels"] = labels
            forward_kwargs["mtp_loss_mask"] = mtp_loss_mask
        if entropy_stash is None:
            return model(input_ids=input_ids, attention_mask=attention_mask, sft_targets=sft_targets, **forward_kwargs)
        capture: dict = {}
        token = _entropy_capture.set(capture)
        try:
            result = model(
                input_ids=input_ids, attention_mask=attention_mask, sft_targets=sft_targets, **forward_kwargs
            )
        finally:
            _entropy_capture.reset(token)
        entropy_stash["entropy"] = capture.get("entropy")
        return result
    # MTP-patched models (Qwen3.8/qwen4_exp) consume the final hidden states
    # in their forward hook; without this the MTP loss silently never runs.
    inner = model if getattr(model, "mtp", None) is not None else getattr(model, "model", model)
    if getattr(inner, "mtp", None) is not None:
        forward_kwargs["output_hidden_states"] = True
        if labels is not None:
            forward_kwargs["labels"] = labels
            forward_kwargs["mtp_loss_mask"] = mtp_loss_mask
            forward_kwargs["mtp_only_labels"] = True
    logits = model(input_ids=input_ids, attention_mask=attention_mask, **forward_kwargs).logits

    ulysses_group, _ulysses_rank, ulysses_size = _ulysses_cp_context()
    if ulysses_size > 1:
        batch_size = input_ids.size(0)
        # Build global next-token targets before sharding; -100 ignores padding and the last position.
        targets = torch.full(input_ids.shape, -100, dtype=torch.long, device=input_ids.device)
        targets[:, :-1] = input_ids[:, 1:]
        targets = _cp_shard_targets(targets, ulysses_group, logits.size(1))
        if logits.size(1) != targets.size(1):
            raise ValueError(
                "Ulysses CP shape mismatch: local logits cover "
                f"{logits.size(1)} positions but the target shard has {targets.size(1)}. "
                "The model forward must shard the fused sequence post-fusion across "
                "the ulysses group (qwen4_exp: built into fsdp_turbo's consolidated "
                "modeling_qwen4_exp forward; other recipes: via module_patches) — "
                "Relax feeds whole samples and never splits batches externally."
            )
        flat_logits = logits.reshape(-1, logits.size(-1))
        flat_targets = targets.reshape(-1)
        nll = torch.empty(flat_logits.size(0), dtype=torch.float32, device=input_ids.device)
        chunk = _NLL_CHUNK_ROWS
        for start in range(0, flat_logits.size(0), chunk):
            end = min(start + chunk, flat_logits.size(0))
            chunk_nll = _fp32_token_cross_entropy(flat_logits[start:end], flat_targets[start:end], temperature)
            nll[start:end] = chunk_nll.to(torch.float32)
        if entropy_stash is not None:
            entropy_stash["entropy"] = _flat_logits_entropy(flat_logits, flat_targets, temperature).reshape(
                batch_size, -1
            )
        return nll.reshape(batch_size, -1)

    shifted_logits = logits[:, :-1]  # view [B, T-1, V]
    batch_size, num_positions, vocab_size = shifted_logits.shape
    flat_logits = shifted_logits.reshape(batch_size * num_positions, vocab_size)
    flat_targets = input_ids[:, 1:].reshape(-1)
    nll = torch.empty(batch_size * num_positions, dtype=torch.float32, device=input_ids.device)
    chunk = _NLL_CHUNK_ROWS
    for start in range(0, batch_size * num_positions, chunk):
        end = min(start + chunk, batch_size * num_positions)
        chunk_nll = _fp32_token_cross_entropy(flat_logits[start:end], flat_targets[start:end], temperature)
        nll[start:end] = chunk_nll.to(torch.float32)
    if entropy_stash is not None:
        entropy_stash["entropy"] = _flat_logits_entropy(flat_logits, flat_targets, temperature).reshape(
            batch_size, num_positions
        )
    return nll.reshape(batch_size, num_positions)


def _take_mtp_loss(model: torch.nn.Module) -> torch.Tensor | None:
    """Consume the MTP loss stashed on the module by the patched forward.

    FSDP2 rebuilds the output dataclass and drops dynamic attributes. Return
    None when no loss was produced, including ``no_grad`` evaluation.
    """
    inner = model if hasattr(model, "_last_mtp_loss") else getattr(model, "model", model)
    mtp_loss = getattr(inner, "_last_mtp_loss", None)
    if mtp_loss is None:
        return None
    inner._last_mtp_loss = None  # consume for the next microbatch
    if isinstance(mtp_loss, list):
        mtp_loss = [loss for loss in mtp_loss if loss is not None]
        if not mtp_loss:
            return None
        mtp_loss = torch.stack(mtp_loss).sum()
    return mtp_loss


def _forward_token_log_probs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    entropy_stash: dict | None = None,
    **model_kwargs,
) -> torch.Tensor:
    """Per-position log-probs of the NEXT token: ``[B, T-1]`` (fp32).

    ``entropy_stash`` mirrors ``_forward_token_nll``: filled with the matching
    per-position policy entropy when requested (``--use-rollout-entropy``).
    """
    targets = input_ids[:, 1:] if getattr(getattr(model, "model", model), "sft_chunk_rows", 0) else None
    return -_forward_token_nll(
        model, input_ids, attention_mask, sft_targets=targets, entropy_stash=entropy_stash, **model_kwargs
    )


def _ensure_mm_token_type_ids(model: torch.nn.Module, input_ids: torch.Tensor, mm_kwargs: dict) -> None:
    """Rebuild Qwen3.5 M-RoPE modality ids when processors omit them.

    Placeholder tokens map to 0=text, 1=image and 2=video, matching
    ``input_ids`` shape. Existing values are discarded to avoid stale
    collation.
    """
    if "image_grid_thw" not in mm_kwargs and "video_grid_thw" not in mm_kwargs:
        return
    # Rebuild this per-token field instead of collating it with per-image fields.
    mm_kwargs.pop("mm_token_type_ids", None)
    image_token_id = None
    video_token_id = None
    for candidate in (model, getattr(model, "model", None)):  # unwrap FSDPTurbo
        config = getattr(candidate, "config", None)
        if config is None:
            continue
        image_token_id = getattr(config, "image_token_id", image_token_id)
        video_token_id = getattr(config, "video_token_id", video_token_id)
    if image_token_id is None and video_token_id is None:
        return  # not a Qwen-style VL config; assume the model needs no marker
    token_type_ids = torch.zeros_like(input_ids)
    if image_token_id is not None:
        token_type_ids[input_ids == int(image_token_id)] = 1
    if video_token_id is not None:
        token_type_ids[input_ids == int(video_token_id)] = 2
    mm_kwargs["mm_token_type_ids"] = token_type_ids


def _collate_multimodal_inputs(
    multimodal_train_inputs: Sequence[Mapping[str, Any] | None] | None,
    microbatch: Sequence[int],
    device: torch.device,
    preserve_vision_metadata: bool = False,
) -> dict[str, Any]:
    """Concatenate multimodal tensors along dim 0 in sample order.

    Qwen-VL grid metadata describes image boundaries, so no padding is needed.
    """
    if multimodal_train_inputs is None:
        return {}
    per_key: dict[str, list[torch.Tensor]] = {}
    for sample_index in microbatch:
        mm = multimodal_train_inputs[sample_index]
        if mm is None:
            continue
        for key, value in mm.items():
            if key == "mm_token_type_ids":
                continue  # per-token field: rebuilt in _ensure_mm_token_type_ids
            tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
            per_key.setdefault(key, []).append(tensor)
    combined = {key: torch.cat(tensors, dim=0) for key, tensors in per_key.items()}
    result = {key: tensor.to(device) for key, tensor in combined.items()}
    if preserve_vision_metadata:
        grids = {}
        for modality in ("image", "video"):
            grid = combined.get(modality + "_grid_thw")
            if grid is not None:
                if grid.device.type != "cpu":
                    raise ValueError("Vision adapters require CPU grid metadata before device transfer")
                grids[modality] = grid.tolist()
        result["_relax_vision_grids"] = grids
    return result


def _slice_response_log_probs(
    token_log_probs: torch.Tensor,
    row: int,
    total_length: int,
    response_length: int,
) -> torch.Tensor:
    """Response-token log-probs for one sample (predicted at positions t-1)."""
    start = total_length - response_length
    return token_log_probs[row, start - 1 : total_length - 1]


@torch.no_grad()
def compute_rollout_log_probs(
    model: torch.nn.Module,
    rollout_data: Mapping[str, Any],
    microbatches: Sequence[Sequence[int]],
    device: torch.device,
    temperature: float = 1.0,
    routing_replay: Any | None = None,
    rollout_id: int | None = None,
) -> list[torch.Tensor]:
    """Recompute response log-probs when rollout log-probs are not reused."""
    model.eval()
    tokens = rollout_data["tokens"]
    mm_inputs = rollout_data.get("multimodal_train_inputs")
    ulysses_group, ulysses_rank, ulysses_size = _ulysses_cp_context()
    log_probs: list[torch.Tensor | None] = [None] * len(tokens)
    # Retained eval graphs can exhaust HBM and hang the NPU at the next HCCL collective.
    with torch.no_grad():
        for microbatch in microbatches:
            performance = getattr(getattr(model, "config", None), "relax_performance", None)
            if getattr(performance, "use_packing", False):
                from .packed_rl import packed_response_log_probs

                try:
                    packed, _ = packed_response_log_probs(
                        model,
                        rollout_data,
                        microbatch,
                        device,
                        temperature=temperature,
                        routing_replay=routing_replay,
                        rollout_id=rollout_id,
                    )
                finally:
                    if routing_replay is not None:
                        routing_replay.clear()
                for sample_index, sample_log_probs in zip(microbatch, packed):
                    log_probs[sample_index] = sample_log_probs.clone()
                continue
            input_ids, attention_mask = _pad_batch([tokens[i] for i in microbatch], device)
            # Multimodal batches forward per-sample vision inputs alongside the
            # token ids (SFT parity): without them the visual tower would see
            # bare image placeholder tokens and train on wrong log-probs.
            mm_kwargs = _collate_multimodal_inputs(
                mm_inputs,
                microbatch,
                device,
                preserve_vision_metadata=getattr(getattr(model, "model", model), "_relax_vision_metadata", False),
            )
            if routing_replay is not None:
                routing_replay.begin_padded(
                    rollout_data,
                    microbatch,
                    input_ids.shape[1],
                    device,
                    rollout_id=rollout_id,
                    cp_size=ulysses_size,
                )
            try:
                token_log_probs = _forward_token_log_probs(
                    model, input_ids, attention_mask, temperature=temperature, **mm_kwargs
                )
            finally:
                if routing_replay is not None:
                    routing_replay.clear()
            for sample_index, log_prob in zip(
                microbatch,
                _padded_response_log_probs(
                    token_log_probs, microbatch, rollout_data, ulysses_group, ulysses_rank, ulysses_size
                )[0],
            ):
                log_probs[sample_index] = log_prob.clone()
    model.train()
    return [lp for lp in log_probs if lp is not None]


_CONSISTENCY_BUCKETS = (1, 4, 16, 64)
_CONSISTENCY_BUCKET_NAMES = ("0", "1_3", "4_15", "16_63", "64p")


def _empty_consistency_metrics() -> dict[str, float]:
    """Uniform zero-valued key set for ranks with no supervised tokens.

    The actor all-reduces one flat tensor built from this key set, so every
    data-group rank must contribute the same keys even when its local
    microbatch is empty.
    """
    metrics: dict[str, float] = {
        "train_rollout_prob_count": 0.0,
        "train_rollout_prob_abs_max": 0.0,
        "train_rollout_logprob_abs_max": 0.0,
        "train_rollout_prob_max_microbatch_abs_p99": 0.0,
        "train_rollout_logprob_max_microbatch_abs_p99": 0.0,
    }
    for prefix in ("prob", "logprob"):
        for suffix in ("sum_x", "sum_y", "sum_xy", "sum_x2", "sum_y2"):
            metrics[f"train_rollout_{prefix}_{suffix}"] = 0.0
    for name in _CONSISTENCY_BUCKET_NAMES:
        metrics[f"train_rollout_bucket_count_{name}"] = 0.0
        metrics[f"train_rollout_prob_abs_sum_{name}"] = 0.0
        metrics[f"train_rollout_logprob_abs_sum_{name}"] = 0.0
    return metrics


def _masked_cat(values: Sequence[torch.Tensor], masks: Sequence[torch.Tensor]) -> torch.Tensor | None:
    """Concatenate the valid entries of per-sample tensors."""
    parts: list[torch.Tensor] = []
    for value, mask in zip(values, masks):
        flat_mask = mask.reshape(-1).to(dtype=torch.bool)
        if flat_mask.any():
            parts.append(value.reshape(-1)[flat_mask])
    if not parts:
        return None
    return torch.cat(parts)


def _pearson_from_sums(
    n: float,
    sx: float,
    sy: float,
    sxy: float,
    sx2: float,
    sy2: float,
    *,
    minimum_n: float = 2.0,
) -> float:
    # Step-level sums are scaled by the data-group denominator, so their n is a
    # scaled count rather than an integer; Pearson is invariant under that
    # uniform scaling. The caller passes minimum_n=0 there and relies on the
    # variance denominator, while a per-microbatch n=1 stays undefined. The
    # accumulators are centered by a shared reference (see
    # consistency_reference_stats) so this raw-moment formula stays stable.
    if n < minimum_n:
        return float("nan")
    numerator = n * sxy - sx * sy
    variance_x = n * sx2 - sx * sx
    variance_y = n * sy2 - sy * sy
    denominator = math.sqrt(max(variance_x, 0.0) * max(variance_y, 0.0))
    if denominator <= 0.0:
        return float("nan")
    return numerator / denominator


def consistency_reference_stats(
    rollout_data: Mapping[str, Any], device: torch.device, group: Any
) -> dict[str, float] | None:
    """Data-group means used to center the Pearson accumulators.

    FP32 raw moments of log-probs near -1 lose the tiny variance to
    cancellation in ``n*sum(x^2) - sum(x)^2``. Centering every microbatch and
    rank by the same global means keeps the second moments representable while
    the reduction stays in FP32 (NPU collectives reject float64).
    """
    train = rollout_data.get("log_probs")
    rollout = rollout_data.get("rollout_log_probs")
    masks = rollout_data.get("loss_masks") or []
    sums = torch.zeros(5, dtype=torch.float32, device=device)
    if train is not None and rollout is not None:
        for index, mask in enumerate(masks):
            if index >= len(train) or index >= len(rollout):
                continue
            mask = mask.to(device=device, dtype=torch.bool).reshape(-1)
            x = train[index].to(device=device, dtype=torch.float32).reshape(-1)
            y = rollout[index].to(device=device, dtype=torch.float32).reshape(-1)
            if mask.numel() != x.numel() or mask.numel() != y.numel() or not mask.any():
                continue
            x = x[mask]
            y = y[mask]
            sums[0] += x.numel()
            sums[1] += x.sum()
            sums[2] += y.sum()
            sums[3] += x.exp().sum()
            sums[4] += y.exp().sum()
    dist.all_reduce(sums, group=group)
    count = float(sums[0])
    if count <= 0:
        return None
    return {
        "logprob_x": float(sums[1]) / count,
        "logprob_y": float(sums[2]) / count,
        "prob_x": float(sums[3]) / count,
        "prob_y": float(sums[4]) / count,
    }


def _moment_sums(
    x: torch.Tensor,
    y: torch.Tensor,
    ref_x: float,
    ref_y: float,
) -> tuple[float, float, float, float, float]:
    """Raw sums of one centered pair ``(sx, sy, sxy, sx2, sy2)``."""
    centered_x = x - ref_x
    centered_y = y - ref_y
    return (
        float(centered_x.sum()),
        float(centered_y.sum()),
        float((centered_x * centered_y).sum()),
        float((centered_x * centered_x).sum()),
        float((centered_y * centered_y).sum()),
    )


def _consistency_micro_metrics(
    train_side: Sequence[torch.Tensor],
    rollout_side: Sequence[torch.Tensor],
    masks: Sequence[torch.Tensor],
    *,
    microbatch: Sequence[int],
    rollout_id: int | None,
    shifts: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Centered sums for step-level Pearson/bucket stats plus a per-microbatch
    log.

    Sums and counts share the caller's metric_scale, so mean and Pearson ratios
    are unchanged. ``shifts`` holds the data-group means used to center both
    sides for the step-level accumulators; per-microbatch diagnostic pearsons
    re-center on the microbatch itself. Without shifts each microbatch centers
    by its own mean. Max keys and the max-over-microbatches p99 keys are
    reduced with MAX by the caller. The p99 key is the largest per-microbatch
    p99, not the step-level p99 over all tokens, so it is named
    ``max_microbatch_abs_p99``; per-microbatch values are also logged for the
    first few rollouts so a long-response run exposes where the error
    accumulates.
    """
    if not train_side or not rollout_side or len(train_side) != len(masks) or len(rollout_side) != len(masks):
        return _empty_consistency_metrics()
    train_logprobs = _masked_cat(train_side, masks)
    rollout_logprobs = _masked_cat(rollout_side, masks)
    if train_logprobs is None or rollout_logprobs is None or train_logprobs.numel() == 0:
        return _empty_consistency_metrics()
    device = train_logprobs.device
    train_logprobs = train_logprobs.float()
    rollout_logprobs = rollout_logprobs.float()
    train_probs = train_logprobs.exp()
    rollout_probs = rollout_logprobs.exp()

    positions = []
    for mask in masks:
        flat_mask = mask.reshape(-1).to(dtype=torch.bool)
        if flat_mask.any():
            positions.append(torch.arange(flat_mask.numel(), device=device)[flat_mask])
    position = torch.cat(positions) if positions else torch.empty(0, dtype=torch.long, device=device)

    prob_abs = (train_probs - rollout_probs).abs()
    lp_abs = (train_logprobs - rollout_logprobs).abs()

    n = float(train_probs.numel())
    if shifts is None:
        # Center each side by its own mean so the FP32 second moments keep the
        # (possibly tiny) variance instead of cancelling against ~1 values.
        prob_ref_x = float(train_probs.double().mean())
        prob_ref_y = float(rollout_probs.double().mean())
        lp_ref_x = float(train_logprobs.double().mean())
        lp_ref_y = float(rollout_logprobs.double().mean())
    else:
        prob_ref_x = float(shifts["prob_x"])
        prob_ref_y = float(shifts["prob_y"])
        lp_ref_x = float(shifts["logprob_x"])
        lp_ref_y = float(shifts["logprob_y"])
    prob_sx, prob_sy, prob_sxy, prob_sx2, prob_sy2 = _moment_sums(train_probs, rollout_probs, prob_ref_x, prob_ref_y)
    lp_sx, lp_sy, lp_sxy, lp_sx2, lp_sy2 = _moment_sums(train_logprobs, rollout_logprobs, lp_ref_x, lp_ref_y)

    metrics = {
        "train_rollout_prob_count": n,
        "train_rollout_prob_sum_x": prob_sx,
        "train_rollout_prob_sum_y": prob_sy,
        "train_rollout_prob_sum_xy": prob_sxy,
        "train_rollout_prob_sum_x2": prob_sx2,
        "train_rollout_prob_sum_y2": prob_sy2,
        "train_rollout_logprob_sum_x": lp_sx,
        "train_rollout_logprob_sum_y": lp_sy,
        "train_rollout_logprob_sum_xy": lp_sxy,
        "train_rollout_logprob_sum_x2": lp_sx2,
        "train_rollout_logprob_sum_y2": lp_sy2,
        "train_rollout_prob_abs_max": float(prob_abs.max()),
        "train_rollout_logprob_abs_max": float(lp_abs.max()),
        "train_rollout_prob_max_microbatch_abs_p99": float(torch.quantile(prob_abs.cpu(), 0.99)),
        "train_rollout_logprob_max_microbatch_abs_p99": float(torch.quantile(lp_abs.cpu(), 0.99)),
    }

    # right=True puts values equal to a boundary into the bucket named by that
    # boundary (position 1 -> "1_3", 4 -> "4_15", 16 -> "16_63", 64 -> "64p").
    bucket_ids = torch.bucketize(position, torch.tensor(_CONSISTENCY_BUCKETS, device=device), right=True)
    bucket_summary: dict[str, dict[str, float]] = {}
    for index, name in enumerate(_CONSISTENCY_BUCKET_NAMES):
        selected = bucket_ids == index
        count = int(selected.sum())
        metrics[f"train_rollout_bucket_count_{name}"] = float(count)
        if count:
            prob_selected = prob_abs[selected]
            lp_selected = lp_abs[selected]
            metrics[f"train_rollout_prob_abs_sum_{name}"] = float(prob_selected.sum())
            metrics[f"train_rollout_logprob_abs_sum_{name}"] = float(lp_selected.sum())
            bucket_summary[name] = {
                "count": count,
                "prob_abs_mean": float(prob_selected.mean()),
                "prob_abs_max": float(prob_selected.max()),
                "logprob_abs_mean": float(lp_selected.mean()),
                "logprob_abs_max": float(lp_selected.max()),
            }
        else:
            metrics[f"train_rollout_prob_abs_sum_{name}"] = 0.0
            metrics[f"train_rollout_logprob_abs_sum_{name}"] = 0.0

    if rollout_id is None or int(rollout_id) < 3:
        # Diagnose each microbatch against its own means: the shared step-level
        # center can sit far from a rank's microbatch, which re-introduces the
        # FP32 cancellation the accumulators were centered to avoid.
        local_prob_sums = _moment_sums(
            train_probs,
            rollout_probs,
            float(train_probs.double().mean()),
            float(rollout_probs.double().mean()),
        )
        local_lp_sums = _moment_sums(
            train_logprobs,
            rollout_logprobs,
            float(train_logprobs.double().mean()),
            float(rollout_logprobs.double().mean()),
        )
        summary = {
            "rollout": None if rollout_id is None else int(rollout_id),
            "mb": [int(index) for index in microbatch],
            "n": int(n),
            "train_logprob_mean": lp_ref_x + lp_sx / n,
            "rollout_logprob_mean": lp_ref_y + lp_sy / n,
            "train_prob_mean": prob_ref_x + prob_sx / n,
            "rollout_prob_mean": prob_ref_y + prob_sy / n,
            "prob_pearson": _pearson_from_sums(n, *local_prob_sums),
            "prob_abs_max": metrics["train_rollout_prob_abs_max"],
            "prob_abs_p99": metrics["train_rollout_prob_max_microbatch_abs_p99"],
            "logprob_pearson": _pearson_from_sums(n, *local_lp_sums),
            "logprob_abs_max": metrics["train_rollout_logprob_abs_max"],
            "logprob_abs_p99": metrics["train_rollout_logprob_max_microbatch_abs_p99"],
            "buckets": bucket_summary,
        }
        logger.info("[fsdp_turbo] consistency %s", json.dumps(summary, sort_keys=True))
    return metrics


def finalize_consistency_metrics(metrics: dict[str, float]) -> None:
    """Convert accumulated centered sums into step-level ratios in place.

    Called after the data-group all-reduce. The centered sums and counts are
    removed so the step log keeps only interpretable values. The per-position
    buckets collapse into one unsuffixed ``train_rollout_{prob,logprob}_abs_diff``
    (token-count-weighted over every supervised token, same name as the Megatron
    metric), so runs whose tokens all sit in one bucket (e.g. one-token
    responses) still report an overall diff.
    """
    count = metrics.pop("train_rollout_prob_count", None)
    if count is None:
        return
    n = float(count)
    keys = {
        "prob": (
            "train_rollout_prob_sum_x",
            "train_rollout_prob_sum_y",
            "train_rollout_prob_sum_xy",
            "train_rollout_prob_sum_x2",
            "train_rollout_prob_sum_y2",
        ),
        "logprob": (
            "train_rollout_logprob_sum_x",
            "train_rollout_logprob_sum_y",
            "train_rollout_logprob_sum_xy",
            "train_rollout_logprob_sum_x2",
            "train_rollout_logprob_sum_y2",
        ),
    }
    for label, names in keys.items():
        values = [metrics.pop(name, None) for name in names]
        if any(value is None for value in values):
            continue
        metrics[f"train_rollout_{label}_pearson"] = _pearson_from_sums(n, *values, minimum_n=0.0)
    total_prob_sum = 0.0
    total_lp_sum = 0.0
    total_prob_count = 0.0
    total_lp_count = 0.0
    for name in _CONSISTENCY_BUCKET_NAMES:
        bucket_count = metrics.pop(f"train_rollout_bucket_count_{name}", None)
        prob_sum = metrics.pop(f"train_rollout_prob_abs_sum_{name}", None)
        lp_sum = metrics.pop(f"train_rollout_logprob_abs_sum_{name}", None)
        if bucket_count is None or bucket_count <= 0.0:
            continue
        if prob_sum is not None:
            metrics[f"train_rollout_prob_abs_diff_{name}"] = prob_sum / bucket_count
            total_prob_sum += prob_sum
            total_prob_count += bucket_count
        if lp_sum is not None:
            metrics[f"train_rollout_logprob_abs_diff_{name}"] = lp_sum / bucket_count
            total_lp_sum += lp_sum
            total_lp_count += bucket_count
    # Token-count-weighted, not a mean of bucket means: the buckets hold very
    # different token counts (long responses concentrate in "64p"). Each
    # family carries its own count, so one family's missing sums cannot
    # emit a zero-valued overall ratio for the other.
    if total_prob_count > 0.0:
        metrics["train_rollout_prob_abs_diff"] = total_prob_sum / total_prob_count
    if total_lp_count > 0.0:
        metrics["train_rollout_logprob_abs_diff"] = total_lp_sum / total_lp_count


def _rl_mtp_inputs(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    rollout_data: Mapping[str, Any],
    microbatch: Sequence[int],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build MTP labels and a supervision mask for a GRPO microbatch.

    ``mtp_loss_mask[i]`` marks "predicting token ``i + 1`` is supervised" — the
    same next-token frame as Megatron's ``full_loss_masks``: every supervised
    response token is predicted from the previous position, including the first
    response token from the last prompt position. Zero-supervision microbatches
    keep the all-``False`` mask: every rank of the shared FSDP/EP group must
    enter the same MTP collectives (``packed_rl`` holds the same contract), and
    the resulting zero loss contributes no gradient while the communication
    stays aligned.
    """
    total_lengths = rollout_data["total_lengths"]
    response_lengths = rollout_data["response_lengths"]
    loss_masks = rollout_data["loss_masks"]
    labels = input_ids.masked_fill(~attention_mask.bool(), -100)
    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for row, sample_index in enumerate(microbatch):
        total_length = int(total_lengths[sample_index])
        response_length = int(response_lengths[sample_index])
        start = total_length - response_length
        if response_length < 1 or start < 1:
            continue
        response_mask = loss_masks[sample_index].to(device=device, dtype=torch.bool)
        if response_mask.numel() != response_length:
            raise ValueError(
                f"loss_masks[{sample_index}] has {response_mask.numel()} entries "
                f"but the response has {response_length} tokens"
            )
        mask[row, start - 1 : total_length - 1] = response_mask
    return labels, mask


def grpo_microbatch_loss(
    model: torch.nn.Module,
    args,
    rollout_data: Mapping[str, Any],
    microbatch: Sequence[int],
    device: torch.device,
    *,
    step_sample_count: float | None = None,
    step_token_count: float | None = None,
    mtp_loss_scaling: float | None = None,
    routing_replay: Any | None = None,
    rollout_id: int | None = None,
    consistency_shifts: Mapping[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute GRPO clipped-surrogate loss for one microbatch.

    Accumulate per-sample masked token means over the complete step. The actor
    supplies data-group-averaged sample/token counts for unequal ranks; absent
    overrides, use the complete local batch rather than this microbatch.

    ``--use-rollout-entropy`` reports the per-token policy entropy as the
    ``entropy_loss`` metric (Megatron parity, monitoring only: the entropy
    bonus stays unimplemented, ``entropy_coef`` must remain 0). The aggregate
    follows the loss regime: the per-sample masked mean by default, the
    global token-weighted mean (same denominator as ``pg_loss``) under
    ``--calculate-per-token-loss`` / token-global normalization.
    """
    tokens = rollout_data["tokens"]
    total_lengths = rollout_data["total_lengths"]
    response_lengths = rollout_data["response_lengths"]
    loss_masks = rollout_data["loss_masks"]
    advantages = rollout_data["advantages"]
    old_log_probs = rollout_data["rollout_log_probs" if args.use_rollout_logprobs else "log_probs"]

    if routing_replay is not None:
        # Drop any payload left by a previous microbatch; the forward below
        # installs the current one. The actor clears it again after backward.
        routing_replay.clear()

    packed_log_probs = packed_entropy = position_entropy = None
    response_log_probs: list[torch.Tensor] | None = None
    response_entropies: list[torch.Tensor] | None = None
    performance = getattr(getattr(model, "config", None), "relax_performance", None)
    ulysses_group, ulysses_rank, ulysses_size = _ulysses_cp_context()
    if getattr(performance, "use_packing", False):
        from .packed_rl import packed_response_log_probs

        packed_log_probs, packed_entropy = packed_response_log_probs(
            model,
            rollout_data,
            microbatch,
            device,
            temperature=float(args.rollout_temperature),
            with_mtp=bool(mtp_loss_scaling),
            with_entropy=getattr(args, "use_rollout_entropy", False),
            routing_replay=routing_replay,
            rollout_id=rollout_id,
        )
    else:
        input_ids, attention_mask = _pad_batch([tokens[i] for i in microbatch], device)
        # Multimodal batches forward per-sample vision inputs alongside the
        # token ids (SFT parity); text-only rollouts produce no multimodal_train_inputs.
        mm_kwargs = _collate_multimodal_inputs(
            rollout_data.get("multimodal_train_inputs"),
            microbatch,
            device,
            preserve_vision_metadata=getattr(getattr(model, "model", model), "_relax_vision_metadata", False),
        )
        if routing_replay is not None:
            routing_replay.begin_padded(
                rollout_data,
                microbatch,
                input_ids.shape[1],
                device,
                rollout_id=rollout_id,
                cp_size=ulysses_size,
            )
        mtp_labels = None
        mtp_loss_mask = None
        if mtp_loss_scaling:
            mtp_labels, mtp_loss_mask = _rl_mtp_inputs(input_ids, attention_mask, rollout_data, microbatch, device)
        entropy_stash = {} if getattr(args, "use_rollout_entropy", False) else None
        token_log_probs = _forward_token_log_probs(
            model,
            input_ids,
            attention_mask,
            temperature=float(args.rollout_temperature),
            labels=mtp_labels,
            mtp_loss_mask=mtp_loss_mask,
            entropy_stash=entropy_stash,
            **mm_kwargs,
        )
        position_entropy = None
        if entropy_stash is not None:
            position_entropy = entropy_stash.get("entropy")
            if position_entropy is None:
                raise RuntimeError(
                    "use_rollout_entropy requested but the fused forward produced no token entropy. "
                    "Install the LM-head capture via install_entropy_head_capture."
                )
        response_log_probs, response_entropies = _padded_response_log_probs(
            token_log_probs,
            microbatch,
            rollout_data,
            ulysses_group,
            ulysses_rank,
            ulysses_size,
            position_entropy,
        )

    if ulysses_size > 1:
        forward_log_probs = packed_log_probs if packed_log_probs is not None else response_log_probs
        non_empty = [logp for logp in forward_log_probs if logp.numel()]
        if non_empty and not any(logp.requires_grad for logp in non_empty):
            # The forward-level diagnostics inside _padded_response_log_probs
            # fire when the model output itself is detached, so reaching this
            # point means the CP fragment collective lost the graph — not the
            # fused-CE head.
            raise RuntimeError(
                "Ulysses CP: recomputed response log-probs carry no autograd graph after the "
                "CP fragment gather. The model forward stayed attached (its own diagnostics "
                "did not fire), so the break is in _gather_fragments' collective autograd — "
                "check the torch/torch_npu build's autograd support for the all-gather "
                "primitive it uses (torch.distributed.nn.functional.all_gather)."
            )

    tis_active = bool(getattr(args, "use_tis", False))
    train_side_log_probs = rollout_data.get("log_probs")
    rollout_log_probs = rollout_data.get("rollout_log_probs")
    if tis_active and rollout_log_probs is None:
        raise ValueError("--use-tis requires rollout_log_probs from the rollout engine")
    train_side: list[torch.Tensor] = []
    rollout_side: list[torch.Tensor] = []
    consistency_masks: list[torch.Tensor] = []
    ratio_clipped_frac = 0.0
    pg_losses: list[torch.Tensor] = []
    sampled_nlls: list[torch.Tensor] = []
    sampled_entropies: list[torch.Tensor] = []
    sampled_entropy_sums: list[torch.Tensor] = []
    tis_loss_tokens: list[torch.Tensor] = []
    tis_clipped: list[torch.Tensor] = []
    tis_new_logps: list[torch.Tensor] = []
    tis_old_logps: list[torch.Tensor] = []
    for row, sample_index in enumerate(microbatch):
        response_length = int(response_lengths[sample_index])
        new_logp = packed_log_probs[row] if packed_log_probs is not None else response_log_probs[row]
        old_logp = old_log_probs[sample_index].to(device=new_logp.device, dtype=new_logp.dtype)
        adv = advantages[sample_index].to(device=new_logp.device, dtype=torch.float32)
        mask = loss_masks[sample_index].to(device=new_logp.device, dtype=torch.float32)

        if response_entropies is not None or packed_entropy is not None:
            response_entropy = packed_entropy[row] if packed_entropy is not None else response_entropies[row]
            sampled_entropies.append((response_entropy * mask).sum() / mask.sum().clamp(min=1.0))
            sampled_entropy_sums.append((response_entropy * mask).detach().sum())

        if train_side_log_probs is not None:
            train_side.append(train_side_log_probs[sample_index].to(device=new_logp.device, dtype=new_logp.dtype))
        else:
            # --use-rollout-logprobs without the mismatch recompute: the fresh
            # training forward is the train-side reference.
            train_side.append(new_logp.detach())
        if rollout_log_probs is not None:
            rollout_row = rollout_log_probs[sample_index]
            if rollout_row.numel() != response_length:
                raise ValueError(
                    f"rollout_log_probs[{sample_index}] has {rollout_row.numel()} entries "
                    f"but the response has {response_length} tokens"
                )
            rollout_side.append(rollout_row.to(device=new_logp.device, dtype=new_logp.dtype))
        consistency_masks.append(mask)

        clip_eps = float(args.eps_clip)
        high = args.eps_clip_high
        high = clip_eps if high is None else float(high)
        # The shared helper is torch.compile-decorated for CUDA. Its eager
        # function keeps the same math without invoking CUDA Inductor on NPU.
        loss_fn = compute_policy_loss
        if new_logp.device.type in ("npu", "privateuseone"):
            loss_fn = getattr(loss_fn, "_torchdynamo_orig_callable", loss_fn)
        loss_per_token, clipped = loss_fn(
            old_logp - new_logp,
            adv.detach(),
            clip_eps,
            high,
            args.eps_clip_c,
        )
        if tis_active:
            # The TIS pass reweights the per-token loss after the loop; the
            # masked aggregates then follow the loss-effective (possibly
            # TIS-modified) masks once the reweight lands.
            tis_loss_tokens.append(loss_per_token)
            tis_clipped.append(clipped)
            tis_new_logps.append(new_logp)
            tis_old_logps.append(old_logp)
        else:
            with torch.no_grad():
                ratio_clipped_frac += ((clipped * mask).sum() / mask.sum().clamp(min=1.0)).item() / len(microbatch)
                sampled_nlls.append((-new_logp * mask).sum() / mask.sum().clamp(min=1.0))

            pg_losses.append((loss_per_token * mask).sum() / mask.sum().clamp(min=1.0))

    # Off-policy TIS correction: the reweight happens on the concatenated
    # per-token losses; modified masks (rejection sampling) drive the loss
    # reduction while the TIS/mismatch diagnostics below keep the original
    # pre-correction masks (Megatron parity).
    eff_masks: list[torch.Tensor] | None = None
    tis_metrics: dict[str, torch.Tensor] = {}
    if tis_active:
        custom_tis = getattr(args, "custom_tis_function_path", None) is not None
        if custom_tis:
            tis_func = load_function(args.custom_tis_function_path)
        else:
            tis_func = vanilla_tis_function
        response_sizes = [int(response_lengths[i]) for i in microbatch]
        # Snapshot the train-side ratio before the callback: a custom TIS/RS
        # function may rewrite its inputs in place (Megatron contract), and
        # the ois / consistency diagnostics below must stay pre-correction.
        ois = [(new - old).detach().exp() for new, old in zip(tis_new_logps, tis_old_logps, strict=True)]
        if custom_tis:
            # Isolate the callback inputs so in-place rewrites cannot leak
            # into the diagnostics or the caller's rollout_data tensors.
            callback_train = [t.clone() for t in train_side]
            callback_rollout = [t.clone() for t in rollout_side]
            callback_masks = [m.clone() for m in consistency_masks]
        else:
            callback_train = train_side
            callback_rollout = rollout_side
            callback_masks = consistency_masks
        pg_loss_cat, modified_masks, tis_metrics = tis_func(
            args=args,
            pg_loss=torch.cat(tis_loss_tokens),
            train_log_probs=callback_train,
            rollout_log_probs=callback_rollout,
            loss_masks=callback_masks,
            total_lengths=[int(total_lengths[i]) for i in microbatch],
            response_lengths=response_sizes,
        )
        if not isinstance(modified_masks, list) or len(modified_masks) != len(microbatch):
            raise ValueError("the TIS function must return one modified mask per microbatch sample")
        if pg_loss_cat.numel() != sum(response_sizes):
            raise ValueError(
                f"the TIS function returned {pg_loss_cat.numel()} loss values for {sum(response_sizes)} response tokens"
            )
        eff_masks = [m.to(device=device, dtype=torch.float32) for m in modified_masks]
        pg_losses = [
            (lp * m).sum() / m.sum().clamp(min=1.0) for lp, m in zip(pg_loss_cat.split(response_sizes), eff_masks)
        ]
        with torch.no_grad():
            ratio_clipped_frac = sum(
                ((clipped * m).sum() / m.sum().clamp(min=1.0)).item() / len(microbatch)
                for clipped, m in zip(tis_clipped, eff_masks)
            )
            sampled_nlls = [(-logp * m).sum() / m.sum().clamp(min=1.0) for logp, m in zip(tis_new_logps, eff_masks)]

    from relax.algorithms import get_algorithm

    is_token_global = get_algorithm(args.advantage_estimator).advantage_normalization == "token_global"
    if is_token_global or args.calculate_per_token_loss:
        # Weight sample means by supervised tokens so microbatch gradients sum to the global token mean.
        local_total = step_token_count
        if local_total is None:
            local_total = sum(float(torch.as_tensor(mask).sum()) for mask in loss_masks)
        local_total = float(local_total) if local_total > 0 else 1.0
        if tis_active:
            token_counts = [float(mask.sum()) for mask in eff_masks]
        else:
            token_counts = [float(loss_masks[i].to(torch.float32).sum()) for i in microbatch]
        weighted = torch.stack([pg_loss * count for pg_loss, count in zip(pg_losses, token_counts)]).sum()
        loss = weighted / local_total
    else:
        sample_count = step_sample_count if step_sample_count is not None else len(tokens)
        loss = torch.stack(pg_losses).sum() / max(float(sample_count), 1.0)

    metrics = {
        "pg_loss": float(loss.detach().item()),
        "ratio_clipped_frac": ratio_clipped_frac,
        "sampled_nll": float(torch.stack(sampled_nlls).mean().item()),
    }
    if mtp_loss_scaling:
        mtp_loss = _take_mtp_loss(model)
        if mtp_loss is not None:
            mb_weight = sum(float(loss_masks[i].sum()) for i in microbatch)
            denominator = (
                step_token_count if step_token_count is not None else sum(float(mask.sum()) for mask in loss_masks)
            )
            loss = loss + mtp_loss_scaling * mtp_loss * (mb_weight / (denominator if denominator > 0 else 1.0))
            metrics["mtp_numerator"] = float(mtp_loss.detach().item()) * mb_weight
            metrics["mtp_denominator"] = mb_weight
        else:
            # Keep the metric key set uniform across microbatches: zero
            # supervision means a zero-weight MTP observation.
            metrics["mtp_numerator"] = 0.0
            metrics["mtp_denominator"] = 0.0
    # Megatron parity for --use-rollout-entropy: the policy entropy joins the
    # metrics (train/entropy_loss) over the supervised response masks; the
    # entropy bonus itself stays unimplemented (entropy_coef must be 0).
    # Under the per-token loss regime the entropy follows the same global
    # token weighting as pg_loss (sum over supervised response tokens divided
    # by the step's supervised token count); otherwise it stays the
    # sample-mean aggregate.
    if sampled_entropies:
        if is_token_global or args.calculate_per_token_loss:
            metrics["entropy_loss"] = float(torch.stack(sampled_entropy_sums).sum().item() / local_total)
        else:
            metrics["entropy_loss"] = float(torch.stack(sampled_entropies).mean().item())
    if tis_active:

        def _masked_sample_mean(values: list[torch.Tensor], masks: list[torch.Tensor]) -> float:
            per_sample = [(v * m).sum() / m.sum().clamp(min=1.0) for v, m in zip(values, masks, strict=True)]
            return float(torch.stack(per_sample).mean().item())

        with torch.no_grad():
            # Megatron parity: the TIS/mismatch diagnostics aggregate over the
            # original pre-correction masks.
            for metric_key, metric_value in tis_metrics.items():
                metrics[metric_key] = _masked_sample_mean(list(metric_value.split(response_sizes)), consistency_masks)
            metrics["ois"] = _masked_sample_mean(ois, consistency_masks)
    if args.get_mismatch_metrics:
        with torch.no_grad():
            metrics.update(
                _consistency_micro_metrics(
                    train_side,
                    rollout_side,
                    consistency_masks,
                    microbatch=microbatch,
                    rollout_id=rollout_id,
                    shifts=consistency_shifts,
                )
            )
    return loss, metrics


def _supervised_mask(loss_mask: torch.Tensor, total_length: int, device: torch.device) -> torch.Tensor:
    """Return the next-token supervised mask for positions ``[0, T-1)``.

    Shift left once so position ``i`` supervises token ``i + 1``.
    """
    from relax.utils.sft_utils import align_loss_mask_for_sft

    aligned = align_loss_mask_for_sft(loss_mask.to(dtype=torch.float32))
    return aligned[: total_length - 1].to(device=device)


def _compact_kimi_image_tokens(
    ids: torch.Tensor, grid: torch.Tensor, placeholder: int, merge: tuple[int, int]
) -> torch.Tensor:
    """Keep one marker per image, even for adjacent images without
    separators."""
    if grid.ndim != 2 or grid.shape[1] != 3 or grid.shape[0] == 0:
        raise ValueError("Kimi requires image_grid_thw with shape [images, 3]")
    # Temporal pooling precedes the spatial merger. Each row contributes H*W/(kh*kw) tokens.
    heights, widths = grid[:, 1], grid[:, 2]
    lengths = (heights // merge[0]) * (widths // merge[1])
    positions = torch.where(ids == placeholder)[0]
    starts = lengths.cumsum(0) - lengths
    valid = (heights % merge[0] == 0) & (widths % merge[1] == 0) & (heights > 0) & (widths > 0) & (grid[:, 0] == 1)
    if not valid.all() or lengths.sum() != positions.numel():
        raise ValueError("Kimi image grid/token mismatch")
    first = positions.index_select(0, starts.long())
    last = positions.index_select(0, (starts + lengths - 1).long())
    if not (last - first + 1 == lengths).all():
        raise ValueError("Non-contiguous Kimi image tokens")
    keep = ids != placeholder
    keep[first] = True
    return ids[keep]


def _kimi_token_nll(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    multimodal: dict[str, torch.Tensor],
    device: torch.device,
    *,
    cp_group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    """Run the compact HF forward, but score positions in Relax's expanded
    sequence."""
    if input_ids.size(0) != 1:
        raise ValueError("Kimi FSDPTurbo requires --micro-batch-size 1")
    inner = getattr(model, "model", model)
    config = inner.config
    ids = input_ids[0]
    pixels = multimodal.get("pixel_values")
    grid = multimodal.get("image_grid_thw")
    if (pixels is None) != (grid is None):
        raise ValueError("Kimi requires pixel_values and image_grid_thw together")
    if grid is not None:
        ids = _compact_kimi_image_tokens(
            ids, grid, config.media_placeholder_token_id, config.vision_config.merge_kernel_size
        )
        pixels = pixels.to(device=device)
        grid = grid.to(device=device)
    elif (ids == config.media_placeholder_token_id).any():
        raise ValueError("Kimi image tokens without pixels")

    def shard_fused_inputs(_module: torch.nn.Module, args: tuple, kwargs: dict[str, Any]) -> tuple:
        from fsdp_turbo.distributed.context_parallel.batch import pad_tensor_to_group, split_tensor_to_group

        hidden = kwargs["inputs_embeds"]
        if hidden.shape[:2] != input_ids.shape or kwargs.get("cu_seqlens") is not None:
            raise ValueError("Kimi CP requires a single expanded image/text sequence")
        # Shard after image expansion. Local slicing leaves only local gradients
        # on replicated embeddings. FSDP averages them after the CP loss correction.
        padded = pad_tensor_to_group(hidden, cp_group, dim=1)
        kwargs["inputs_embeds"] = split_tensor_to_group(padded, cp_group, dim=1)
        # Kimi uses no RoPE. Right padding follows all valid queries, so it
        # cannot affect their causal attention and is excluded by the loss mask.
        kwargs["position_ids"] = None
        kwargs["attention_mask"] = None
        return args, kwargs

    positions = torch.where(targets[0] != -100)[0]
    # A prompt-only shard must still traverse the head and participate in backward.
    if positions.numel() == 0:
        positions = targets.new_zeros(1)
        labels = targets.new_full((1,), -100, device=device)
    else:
        labels = targets[0].index_select(0, positions).to(device=device)
    positions = positions.to(device=device)

    def select_hidden(_module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor]:
        hidden = inputs[0]
        if hidden.shape[1] != (targets.shape[1] if cp_group is not None else input_ids.shape[1]):
            raise ValueError("Kimi visual feature expansion differs from the SFT token sequence")
        return (hidden.index_select(1, positions),)

    # Upstream projects every position to FP32 logits. Limit the projection itself, not just CE.
    handle = inner.language_model.lm_head.register_forward_pre_hook(select_hidden)
    shard_handle = None
    try:
        if cp_group is not None:
            shard_handle = inner.language_model.register_forward_pre_hook(shard_fused_inputs, with_kwargs=True)
        compact = ids.unsqueeze(0).to(device=device)
        logits = model(
            input_ids=compact,
            attention_mask=torch.ones_like(compact),
            pixel_values=pixels,
            grid_thws=grid,
            use_cache=False,
            return_dict=True,
        ).logits
    finally:
        handle.remove()
        if shard_handle is not None:
            shard_handle.remove()
    losses = torch.cat(
        [
            _fp32_token_cross_entropy(chunk, target)
            for chunk, target in zip(logits[0].split(_NLL_CHUNK_ROWS), labels.split(_NLL_CHUNK_ROWS), strict=True)
        ]
    )
    if targets.size(1) == 0:
        return losses[:0].view(1, 0)
    return losses.new_zeros(targets.shape).index_copy(1, positions, losses.unsqueeze(0))


def _is_kimi_sft(model: torch.nn.Module) -> bool:
    return getattr(getattr(model, "model", model), "_relax_kimi_sft", False)


def _sft_projection_targets(
    model: torch.nn.Module, input_ids: torch.Tensor, rollout_data: Mapping[str, Any], microbatch: Sequence[int]
) -> torch.Tensor | None:
    inner = getattr(model, "model", model)
    options = get_sft_model_options(inner)
    if not getattr(inner, "sft_chunk_rows", 0) and not options.use_supervised_projection and options.token_nll is None:
        return None

    targets = torch.full_like(input_ids[:, 1:], -100)
    for row, sample_index in enumerate(microbatch):
        length = int(rollout_data["total_lengths"][sample_index])
        mask = _supervised_mask(rollout_data["loss_masks"][sample_index], length, input_ids.device)
        targets[row, : length - 1] = input_ids[row, 1:length].masked_fill(mask == 0, -100)
    return targets


def sft_step_supervised_tokens(rollout_data: Mapping[str, Any]) -> int:
    """Count supervised next-token positions over all samples in the step.

    Complete, unsharded data masks make this a local computation. The caller
    averages these counts over the actual data group for the per-token
    normalizer. The group's size already excludes CP replicas.
    """
    from relax.utils.sft_utils import align_loss_mask_for_sft

    total = 0
    for total_length, mask in zip(rollout_data["total_lengths"], rollout_data["loss_masks"]):
        aligned = align_loss_mask_for_sft(mask.to(dtype=torch.float32))
        total += int(aligned[: int(total_length) - 1].sum().item())
    return total


def _sft_token_nll(
    model: torch.nn.Module,
    rollout_data: Mapping[str, Any],
    microbatch: Sequence[int],
    device: torch.device,
    mtp_loss_scaling: float | None = None,
    *,
    pad_with_eos: bool = True,
) -> torch.Tensor:
    inner = getattr(model, "model", model)
    options = get_sft_model_options(inner)
    kimi = _is_kimi_sft(model)
    input_device = torch.device("cpu") if kimi else device
    tokens = rollout_data["tokens"]
    total_lengths = rollout_data["total_lengths"]
    mm_kwargs = _collate_multimodal_inputs(
        rollout_data.get("multimodal_train_inputs"),
        microbatch,
        input_device,
        preserve_vision_metadata=getattr(inner, "_relax_vision_metadata", False),
    )

    eos_token_id = None
    if pad_with_eos:
        for candidate in (model, getattr(model, "model", None)):  # unwrap FSDPTurbo
            config = getattr(candidate, "config", None)
            for token_config in (getattr(config, "text_config", None), config):
                eos_token_id = getattr(token_config, "eos_token_id", None)
                if isinstance(eos_token_id, (list, tuple)):
                    eos_token_id = eos_token_id[0] if eos_token_id else None
                if eos_token_id is not None:
                    break
            if eos_token_id is not None:
                break
        input_ids, attention_mask = _pad_batch(
            [tokens[i] for i in microbatch], input_device, pad_id_token=eos_token_id
        )
    else:
        input_ids, attention_mask = _pad_batch([tokens[i] for i in microbatch], input_device)
    mtp_labels = None
    mtp_loss_mask = None
    if mtp_loss_scaling:
        mtp_labels = input_ids.masked_fill(~attention_mask.bool(), -100)
        mtp_loss_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for row, sample_index in enumerate(microbatch):
            total_length = int(total_lengths[sample_index])
            supervised = rollout_data["loss_masks"][sample_index].to(device=device, dtype=torch.bool)
            # Position i supervises token i+1, matching Megatron's full_loss_masks.
            mtp_loss_mask[row, : total_length - 1] = supervised[1:total_length]
    targets = _sft_projection_targets(model, input_ids, rollout_data, microbatch)
    if kimi:
        group, _, size = _ulysses_cp_context()
        if size > 1:
            # Shift before sharding so a boundary token predicts the next rank's first token.
            targets = _cp_shard_targets(targets, group, (input_ids.size(1) + size - 1) // size)
        return _kimi_token_nll(model, input_ids, targets, mm_kwargs, device, cp_group=group if size > 1 else None)
    if options.token_nll is not None:
        return options.token_nll(model, input_ids, attention_mask, targets, mm_kwargs, device)
    if options.use_supervised_projection:
        return glm5_next_token_nll(model, input_ids, attention_mask, targets, mm_kwargs, device)
    return _forward_token_nll(
        model,
        input_ids,
        attention_mask,
        labels=mtp_labels,
        mtp_loss_mask=mtp_loss_mask,
        sft_targets=targets,
        **mm_kwargs,
    )


def sft_microbatch_loss(
    model: torch.nn.Module,
    rollout_data: Mapping[str, Any],
    microbatch: Sequence[int],
    device: torch.device,
    num_local_samples: int,
    mtp_loss_scaling: float | None = None,
    per_token_loss: bool = False,
    step_token_count: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute masked next-token NLL for one SFT microbatch.

    By default, average per-sample token means and scale by
    ``len(microbatch) / num_local_samples`` for local-batch accumulation.
    With ``per_token_loss``, divide the raw token sum by ``step_token_count``:
    the whole-step count averaged over the actual data group. Together with
    CP's backward compensation, this offsets FSDP's gradient averaging and
    matches Megatron's global token mean. The caller must skip zero-token steps.

    Ulysses CP reduces NLL sums with forward SUM/backward x CP-size to offset
    FSDP averaging, and reduces grad-free token counts with a plain SUM.
    Positive ``mtp_loss_scaling`` adds the CP-aware MTP loss stashed by the
    patched forward.
    """
    forward_nll = get_sft_model_options(model).native_nll
    if forward_nll is not None:
        nll_sums, token_counts = forward_nll(model, rollout_data, microbatch, device)
        if not per_token_loss and nll_sums.numel() != len(microbatch):
            raise ValueError("A native batch-mean head needs --calculate-per-token-loss for multi-sample SFT.")
        return _normalize_sft_loss(
            model, nll_sums, token_counts, num_local_samples, per_token_loss, step_token_count, None
        )

    performance = getattr(getattr(model, "config", None), "relax_performance", None)
    if len(microbatch) > 1 and getattr(performance, "use_packing", False):
        from .packed_sft import packed_sft_loss

        return packed_sft_loss(
            model, rollout_data, microbatch, device, mtp_loss_scaling, per_token_loss, step_token_count
        )
    total_lengths = rollout_data["total_lengths"]
    token_nll = _sft_token_nll(model, rollout_data, microbatch, device, mtp_loss_scaling)

    ulysses_group, _ulysses_rank, ulysses_size = _ulysses_cp_context()
    nll_sums: list[torch.Tensor] = []
    token_counts: list[torch.Tensor] = []
    for row, sample_index in enumerate(microbatch):
        total_length = int(total_lengths[sample_index])
        mask = _supervised_mask(rollout_data["loss_masks"][sample_index], total_length, device)
        if ulysses_size > 1:
            # token_nll is [B, L] (the local CP shard); align the complete
            # per-sample mask to the same shard.
            nll_row = token_nll[row]
            mask = _cp_local_mask(mask, ulysses_group, token_nll.size(1))
        else:
            nll_row = token_nll[row, : total_length - 1]
        nll_sums.append((nll_row * mask).sum())
        token_counts.append(mask.sum())
    nll_sums = torch.stack(nll_sums)
    token_counts = torch.stack(token_counts)
    if ulysses_size > 1:
        from fsdp_turbo.distributed.context_parallel.loss import cp_all_reduce_forward_backward

        nll_sums = cp_all_reduce_forward_backward(nll_sums, ulysses_group)
        token_counts = token_counts.detach()
        dist.all_reduce(token_counts, op=dist.ReduceOp.SUM, group=ulysses_group)

    return _normalize_sft_loss(
        model, nll_sums, token_counts, num_local_samples, per_token_loss, step_token_count, mtp_loss_scaling
    )


def _normalize_sft_loss(
    model: torch.nn.Module,
    nll_sums: torch.Tensor,
    token_counts: torch.Tensor,
    num_local_samples: int,
    per_token_loss: bool,
    step_token_count: float | None,
    mtp_loss_scaling: float | None,
) -> tuple[torch.Tensor, dict[str, float]]:
    if per_token_loss:
        # Normalize the raw token sum by the grad-free whole-step constant.
        if step_token_count is None or float(step_token_count) <= 0:
            raise ValueError(
                "per-token SFT loss requires a positive step_token_count; "
                "zero supervised-token steps must be skipped by the caller"
            )
        nll_sum = nll_sums.sum()
        mb_token_count = token_counts.sum()
        loss = nll_sum / float(step_token_count)
        metrics = {
            # Per-mb token-mean for display; the caller rebuilds the exact
            # step token-mean from the raw nll_sum / token_count metrics.
            "loss": float((nll_sum / mb_token_count.clamp(min=1.0)).detach().item()),
            "nll_sum": float(nll_sum.detach().item()),
            "token_count": float(mb_token_count.item()),
        }
    else:
        sample_losses = nll_sums / token_counts.clamp(min=1.0)
        mean_loss = sample_losses.mean()
        loss = mean_loss * (len(nll_sums) / num_local_samples)
        metrics = {"loss": float(mean_loss.detach().item())}

    mtp_loss = _take_mtp_loss(model) if mtp_loss_scaling else None
    if mtp_loss is not None:
        if per_token_loss:
            # The patched forward returns an MTP mean; weight each microbatch
            # by its token share in per-token mode.
            micro_share = float(mb_token_count.item()) / float(step_token_count)
        else:
            micro_share = len(nll_sums) / num_local_samples
        loss = loss + mtp_loss_scaling * mtp_loss * micro_share
        metrics["mtp_loss"] = float(mtp_loss.detach().item())
        metric_weight = float(mb_token_count.item()) if per_token_loss else float(len(nll_sums))
        metrics["mtp_numerator"] = metrics["mtp_loss"] * metric_weight
        metrics["mtp_denominator"] = metric_weight
    return loss, metrics


@torch.no_grad()
def sft_microbatch_nll_stats(
    model: torch.nn.Module,
    rollout_data: Mapping[str, Any],
    microbatch: Sequence[int],
    device: torch.device,
) -> tuple[float, int]:
    """Return ``(sum_neg_log_prob, num_supervised_tokens)`` for evaluation.

    PPL is ``exp(sum / count)`` after the DP-wide sum. Ulysses CP statistics
    are already CP-reduced; the actor's later deduplication counts tokens once.
    """
    forward_nll = get_sft_model_options(model).native_nll
    if forward_nll is not None:
        nll_sums, token_counts = forward_nll(model, rollout_data, microbatch, device)
        return float(nll_sums.sum().item()), int(token_counts.sum().item())

    performance = getattr(getattr(model, "config", None), "relax_performance", None)
    if len(microbatch) > 1 and getattr(performance, "use_packing", False):
        from .packed_sft import packed_sft_nll_stats

        nll_sum, count = packed_sft_nll_stats(model, rollout_data, microbatch, device)
        return float(nll_sum.item()), int(count.item())

    total_lengths = rollout_data["total_lengths"]
    token_nll = _sft_token_nll(model, rollout_data, microbatch, device, pad_with_eos=False)

    ulysses_group, _ulysses_rank, ulysses_size = _ulysses_cp_context()
    nll_sums: list[torch.Tensor] = []
    token_counts: list[torch.Tensor] = []
    for row, sample_index in enumerate(microbatch):
        total_length = int(total_lengths[sample_index])
        mask = _supervised_mask(rollout_data["loss_masks"][sample_index], total_length, device)
        if ulysses_size > 1:
            nll_row = token_nll[row]
            mask = _cp_local_mask(mask, ulysses_group, token_nll.size(1))
        else:
            nll_row = token_nll[row, : total_length - 1]
        nll_sums.append((nll_row * mask).sum())
        token_counts.append(mask.sum())
    stats = torch.stack([torch.stack(nll_sums).sum(), torch.stack(token_counts).sum()])
    if ulysses_size > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=ulysses_group)
    return float(stats[0].item()), int(stats[1].item())


def _budget_from_config(model_config):
    """Structural budget: the model config declares num_hidden_layers /
    n_routed_experts (+ hash_moe count derived from mlp_layer_types, legacy
    num_hash_layers).

    Values are informational here; _check_budget cross-validates them against
    the target state dict.
    """
    out = {"N_LAYERS": None, "N_EXPERTS": None, "n_hash": 0}
    if model_config is None:
        return out

    def _attr(name, default=None):
        try:
            v = getattr(model_config, name)
            return v if v is not None else default
        except (AttributeError, TypeError):
            return default

    nl = _attr("num_hidden_layers")
    if nl is None:
        mlt = _attr("mlp_layer_types") or _attr("layer_types")
        nl = len(mlt) if mlt else None
    out["N_LAYERS"] = int(nl) if nl is not None else None
    ne = _attr("n_routed_experts")
    out["N_EXPERTS"] = int(ne) if ne is not None else None
    mlt = _attr("mlp_layer_types")
    if isinstance(mlt, (list, tuple)):
        out["n_hash"] = sum(1 for x in mlt if str(x) in ("hash_moe", "hash"))
    else:
        out["n_hash"] = int(_attr("num_hash_layers", 0) or 0)
    return out


def _check_budget(model_config, derived_layers, derived_experts, strict=False):
    """Cross-check model_config-declared layer/expert budget against values
    derived from the target state dict (ground truth).

    The derived values win on mismatch (a wrong config must never silently
    drive the crop). Returns True when consistent.
    """
    if model_config is None:
        return True

    def _attr(name, default=None):
        try:
            v = getattr(model_config, name)
            return int(v) if v is not None else default
        except (AttributeError, TypeError, ValueError):
            return default

    cfg_layers, cfg_experts = _attr("num_hidden_layers"), _attr("n_routed_experts")
    if cfg_layers is None or cfg_experts is None:
        logger.warning("budget cross-check skipped: model_config lacks num_hidden_layers / n_routed_experts")
        return True
    ok = cfg_layers == derived_layers and cfg_experts == derived_experts
    if ok:
        logger.info(
            f"budget config(layers={cfg_layers} experts={cfg_experts}) == "
            f"derived(layers={derived_layers} experts={derived_experts}) OK"
        )
        return True
    msg = (
        f"budget MISMATCH: config declares layers={cfg_layers} experts={cfg_experts} "
        f"but state dict derives layers={derived_layers} experts={derived_experts}; "
        f"using derived values"
    )
    if strict:
        raise ValueError(msg)
    logger.warning(msg)
    return False


def _pad_load_state(model, src_path, device="cpu", model_config=None, strict=False):
    """Load the 4-layer/16-expert novamlx slice into the adapter in memory.

    Translate keys, pack experts, crop compatible tensors and return load
    stats.
    """
    import glob as _glob
    import os as _os
    import re

    import torch
    from examples.deepseekv4 import load_weights as lw
    from safetensors import safe_open

    def dt(single):
        # top-level keys (head.weight -> lm_head.weight); always add one
        # `model.` layer so lm_head.weight hits model.lm_head.weight.
        return "model." + single

    state = model.state_dict()
    T = set(state.keys())
    stats = {"loaded": 0, "missing_final": [], "skipped_extra": [], "packed": 0, "skipped_shape_mismatch": []}

    # derive the per-config layer/expert budget from the target model state dict
    # Adapters expose the double-prefix layout (model.model.layers.N.*);
    # bare backbones the single-prefix one, so both are accepted.
    _layer_re = re.compile(r"model\.(?:model\.)?layers\.(\d+)\..+")
    _n_layers = [int(m.group(1)) for k in T for m in [_layer_re.fullmatch(k)] if m]
    assert _n_layers, "no model.layers.* keys in target state dict"
    N_LAYERS = 1 + max(_n_layers)
    _gu = [k for k in T if re.fullmatch(r"model\.(?:model\.)?layers\.0\.mlp\.experts\.gate_up_proj", k)]
    assert _gu, "model.layers.0.mlp.experts.gate_up_proj missing"
    N_EXPERTS = int(state[_gu[0]].shape[0])
    _cfg_budget = _budget_from_config(model_config)
    logger.info(
        f"budget from config: layers={_cfg_budget['N_LAYERS']} "
        f"experts={_cfg_budget['N_EXPERTS']} hash_moe={_cfg_budget['n_hash']}"
    )
    _check_budget(model_config, N_LAYERS, N_EXPERTS, strict=strict)

    shards = sorted(_glob.glob(_os.path.join(src_path, "*.safetensors")))
    direct, gate_crop, shared_crop, expert_pack = {}, {}, {}, {}
    for rk in sorted({k for sh in shards for k in __ks(sh)}):
        if rk.startswith("mtp."):
            continue
        m = lw._EXPERT_RE.match(rk)
        if m:
            layer, exp, which = int(m.group(1)), int(m.group(2)), m.group(3)
            if layer >= N_LAYERS or exp >= N_EXPERTS:
                stats["skipped_extra"].append(f"exp {layer}/{exp}")
                continue
            expert_pack.setdefault((layer, exp), {})[which] = rk
            continue
        m = lw._GATE_RE.match(rk)
        if m:
            layer = int(m.group(1))
            if layer >= N_LAYERS:
                stats["skipped_extra"].append(rk)
                continue
            which = m.group(2)
            tgt = dt(
                f"model.layers.{layer}.mlp.gate." + ("weight" if which == "weight" else "e_score_correction_bias")
            )
            if tgt not in T:
                stats["skipped_extra"].append(rk)
                continue
            gate_crop[rk] = tgt
            continue
        m = lw._SHARED_RE.match(rk)
        if m:
            layer = int(m.group(1))
            if layer >= N_LAYERS:
                stats["skipped_extra"].append(rk)
                continue
            proj = {"1": "gate_proj", "2": "down_proj", "3": "up_proj"}[m.group(2)]
            tgt = dt(f"model.layers.{layer}.mlp.shared_experts.{proj}.weight")
            if tgt not in T:
                stats["skipped_extra"].append(rk)
                continue
            shared_crop[rk] = tgt
            continue
        tgt = lw._translate_key(rk)
        if tgt is None:
            stats["skipped_extra"].append(rk)
            continue
        layer = int(rk.split(".")[1]) if rk.startswith("layers.") else -1
        if layer >= N_LAYERS:
            stats["skipped_extra"].append(rk)
            continue
        if ".attn.indexer." in rk and ".self_attn.indexer." in tgt:
            suffix = tgt.split(".self_attn.indexer.", 1)[1]
            tgt = f"model.layers.{layer}.self_attn.compressor.indexer.{suffix}"
        tgt = dt(tgt)
        if tgt not in T:
            stats["skipped_extra"].append(rk)
            continue
        direct[rk] = tgt

    for sh in shards:
        with safe_open(sh, framework="pt", device="cpu") as sf:
            for rk in sf.keys():
                tgt = direct.get(rk) or gate_crop.get(rk) or shared_crop.get(rk)
                if tgt is None:
                    continue
                tensor = sf.get_tensor(rk)
                tt = state[tgt]
                if tuple(tensor.shape) == tuple(tt.shape):
                    state[tgt] = tensor.to(device=device, dtype=tt.dtype)
                    stats["loaded"] += 1
                elif tensor.dim() == tt.dim() and all(a >= b for a, b in zip(tensor.shape, tt.shape)):
                    sl = tuple(slice(0, b) for b in tt.shape)
                    state[tgt] = tensor[sl].to(device=device, dtype=tt.dtype)
                    stats["loaded"] += 1
                else:
                    stats["skipped_shape_mismatch"].append((rk, tuple(tensor.shape), tuple(tt.shape)))

    # expert packing
    if expert_pack:
        need = {}
        for (_l, _e), wm in expert_pack.items():
            for w, k in wm.items():
                need[k] = w
        tensors = {}
        for sh in shards:
            with safe_open(sh, framework="pt", device="cpu") as sf:
                for rk in sf.keys():
                    if rk in need:
                        tensors[rk] = sf.get_tensor(rk)
        n_packed = 0
        for (layer, exp), wm in expert_pack.items():
            gu_key_l = dt(f"model.layers.{layer}.mlp.experts.gate_up_proj")
            dp_key_l = dt(f"model.layers.{layer}.mlp.experts.down_proj")
            if "w1" in wm and "w3" in wm and wm["w1"] in tensors and wm["w3"] in tensors:
                gu = torch.cat([tensors[wm["w1"]], tensors[wm["w3"]]], dim=0).to(dtype=state[gu_key_l].dtype)
                state[gu_key_l][exp] = gu
                n_packed += 1
            if "w2" in wm and wm["w2"] in tensors:
                state[dp_key_l][exp] = tensors[wm["w2"]].to(dtype=state[dp_key_l].dtype)
                n_packed += 1
        stats["packed"] = n_packed
        stats["loaded"] += n_packed

    stats["missing_final"] = sorted(T - set(state.keys()))
    return state, stats


def load_deepseek_v4_weights_sharded(model, src_path, model_config=None, strict=False):
    """Fill the local shards of a wrapped + materialized meta DeepSeek-V4 model
    from the native full-checkpoint safetensors, without any whole-model host
    build (the FSDPTurbo train actor calls this instead of the legacy full-CPU-
    build + _pad_load_state path).

    - non-expert params/buffers (attn / norms / compressors / embed / head /
      shared experts / router): read fully once per key (only a few GiB) and
      re-distribute onto each param's own (mesh, placements) via
      distribute_tensor, then copy into the local shard.
    - per-expert MoE weights (mlp.experts.*): native checkpoint stores one
      tensor per expert (layers.N.ffn.experts.K.w1/w2/w3), so only the local
      expert block (EP Shard(0): offset..offset+local_rows) is read and packed
      (gate||up) per expert; rank memory stays O(local shard).
    """
    import glob as _glob
    import os as _os
    import re as _re

    import torch
    from examples.deepseekv4 import load_weights as lw
    from safetensors import safe_open
    from torch.distributed.tensor import DTensor, distribute_tensor

    state = model.state_dict()  # DTensor-valued local state dict
    T = set(state.keys())

    def _shape(k):
        v = state[k]
        return tuple(v.shape)  # DTensor.shape is the GLOBAL shape

    shp = {k: _shape(k) for k in T}
    _layers = [int(m.group(1)) for k in T for m in [_re.fullmatch(r"model\.(?:model\.)?layers\.(\d+)\..+", k)] if m]
    assert _layers, "no model.layers.* keys in target state dict"
    N_LAYERS = 1 + max(_layers)
    _gu = [k for k in T if _re.fullmatch(r"model\.(?:model\.)?layers\.0\.mlp\.experts\.gate_up_proj", k)]
    assert _gu, "model.layers.0.mlp.experts.gate_up_proj missing"
    N_EXPERTS = int(shp[_gu[0]][0])
    _cfg_budget = _budget_from_config(model_config)
    logger.info(
        f"budget from config: layers={_cfg_budget['N_LAYERS']} "
        f"experts={_cfg_budget['N_EXPERTS']} hash_moe={_cfg_budget['n_hash']}"
    )
    _check_budget(model_config, N_LAYERS, N_EXPERTS, strict=strict)

    def dt(single):
        return "model." + single

    shards = sorted(_glob.glob(_os.path.join(src_path, "*.safetensors")))
    rk_file = {k: sh for sh in shards for k in __ks(sh)}

    small_src = {}  # native rk -> adapter tgt (read fully, small payload)
    exp_src = {}  # (layer, exp, "w1"|"w2"|"w3") -> native rk
    skipped_extra, mismatches = [], []
    for rk in sorted(rk_file):
        if rk.startswith("mtp."):
            continue
        m = lw._EXPERT_RE.match(rk)
        if m:
            layer, exp, which = int(m.group(1)), int(m.group(2)), m.group(3)
            if layer >= N_LAYERS or exp >= N_EXPERTS:
                skipped_extra.append(rk)
                continue
            exp_src[(layer, exp, which)] = rk
            continue
        m = lw._GATE_RE.match(rk)
        if m:
            layer = int(m.group(1))
            if layer >= N_LAYERS:
                skipped_extra.append(rk)
                continue
            tgt = dt(
                f"model.layers.{layer}.mlp.gate." + ("weight" if m.group(2) == "weight" else "e_score_correction_bias")
            )
            if tgt in T:
                small_src[rk] = tgt
            else:
                skipped_extra.append(rk)
            continue
        m = lw._SHARED_RE.match(rk)
        if m:
            layer = int(m.group(1))
            if layer >= N_LAYERS:
                skipped_extra.append(rk)
                continue
            proj = {"1": "gate_proj", "2": "down_proj", "3": "up_proj"}[m.group(2)]
            tgt = dt(f"model.layers.{layer}.mlp.shared_experts.{proj}.weight")
            if tgt in T:
                small_src[rk] = tgt
            else:
                skipped_extra.append(rk)
            continue
        tgt = lw._translate_key(rk)
        if tgt is None:
            skipped_extra.append(rk)
            continue
        layer = int(rk.split(".")[1]) if rk.startswith("layers.") else -1
        if layer >= N_LAYERS:
            skipped_extra.append(rk)
            continue
        if ".attn.indexer." in rk and ".self_attn.indexer." in tgt:
            tgt = f"model.layers.{layer}.self_attn.compressor.indexer." + tgt.split(".self_attn.indexer.", 1)[1]
        tgt = dt(tgt)
        if tgt in T:
            small_src[rk] = tgt
        else:
            skipped_extra.append(rk)

    all_params = dict(model.named_parameters())
    all_params.update(dict(model.named_buffers()))
    required = {name for name, _ in model.named_parameters() if ".mlp.experts." not in name}
    missing = sorted(required.difference(small_src.values()))
    if missing:
        raise ValueError(f"DeepSeek-V4 missing checkpoint tensors: {missing}")
    loaded = 0

    def _scatter(target_key, full):
        """Distribute a full CPU tensor onto the target's own layout and copy
        it into the local shard.

        Returns True on success.
        """
        nonlocal loaded
        pv = all_params[target_key]
        pd = pv.data if hasattr(pv, "data") else pv
        if isinstance(pd, DTensor):
            d = distribute_tensor(full.contiguous(), pd.device_mesh, pd.placements)
            pd._local_tensor.copy_(d.to_local())
        else:
            pd.copy_(full)
        loaded += 1

    for rk in sorted(small_src):
        tgt = small_src[rk]
        pv = all_params.get(tgt)
        if pv is None:
            skipped_extra.append(rk)
            continue
        pd = pv.data if hasattr(pv, "data") else pv
        target_shape = tuple(pd.shape)
        with safe_open(rk_file[rk], framework="pt", device="cpu") as sf:
            full = sf.get_tensor(rk)
        if tuple(full.shape) == target_shape:
            _scatter(tgt, full)
        elif full.dim() == len(target_shape) and all(a >= b for a, b in zip(full.shape, target_shape)):
            _scatter(tgt, full[tuple(slice(0, b) for b in target_shape)])
        else:
            mismatches.append((rk, tuple(full.shape), target_shape))

    if mismatches:
        raise ValueError(f"DeepSeek-V4 incompatible checkpoint tensors: {mismatches}")

    # per-expert weights: local block only
    params = dict(model.named_parameters())
    packed = 0
    open_handles = {}

    def _open(sh):
        h = open_handles.get(sh)
        if h is None:
            h = safe_open(sh, framework="pt", device="cpu")
            open_handles[sh] = h
        return h

    for layer in range(N_LAYERS):
        for proj in ("gate_up_proj", "down_proj"):
            tgt = dt(f"model.layers.{layer}.mlp.experts.{proj}")
            p = params.get(tgt)
            if p is None:
                continue
            pd = p.data
            if not isinstance(pd, DTensor):
                continue  # experts not EP-distributed on this rank
            indices = _compose_dtensor_local_indices(pd.shape, pd.device_mesh, pd.placements)
            local_rows = len(indices[0])
            local_t = torch.empty(tuple(pd._local_tensor.shape), dtype=pd.dtype)
            for i, expert in enumerate(indices[0]):
                projections = ("w1", "w3") if proj == "gate_up_proj" else ("w2",)
                tensors = []
                for projection in projections:
                    key = exp_src.get((layer, expert, projection))
                    if key is None:
                        raise RuntimeError(
                            f"Missing expert weight: layer={layer}, expert={expert}, projection={projection}"
                        )
                    tensor = _open(rk_file[key]).get_tensor(key)
                    expected_shape = (pd.shape[1] // 2, pd.shape[2]) if proj == "gate_up_proj" else tuple(pd.shape[1:])
                    if tuple(tensor.shape) != expected_shape:
                        raise RuntimeError(
                            f"Invalid expert shape: layer={layer}, expert={expert}, projection={projection}, "
                            f"expected={expected_shape}, got={tuple(tensor.shape)}"
                        )
                    tensors.append(tensor)
                tensor = torch.cat(tensors, dim=0) if len(tensors) > 1 else tensors[0]
                for dim, selected in enumerate(indices[1:]):
                    tensor = tensor.index_select(dim, torch.tensor(list(selected), dtype=torch.long))
                local_t[i] = tensor.to(dtype=pd.dtype)
            pd._local_tensor.copy_(local_t)
            packed += local_rows
    loaded += packed
    logger.info(
        f"deepseek_v4 sharded weights loaded: loaded={loaded} packed={packed} "
        f"skipped_extra={len(skipped_extra)} mismatches={len(mismatches)}"
    )
    return {"loaded": loaded, "packed": packed, "skipped_extra": skipped_extra, "mismatches": mismatches}


def _compose_dtensor_local_indices(shape, device_mesh, placements) -> list:
    """Return the global indices of each dimension owned by this rank.

    ``distribute_tensor`` applies placements left to right, and a
    ``_StridedShard`` already encodes the composed right-to-left sharding
    internally.  Composing in reverse scrambles same-dimension stacks such as
    TP+FSDP or VP+VFSDP: values stay inside the checkpoint but land on the
    wrong rows, which is silent and grows with the layer count.
    """
    from torch.distributed.tensor import Replicate, Shard
    from torch.distributed.tensor.placement_types import _StridedShard

    indices = [range(size) for size in shape]
    coordinate = device_mesh.get_coordinate()
    for mesh_dim in range(len(placements)):
        placement = placements[mesh_dim]
        if isinstance(placement, Replicate):
            continue
        if not isinstance(placement, (Shard, _StridedShard)):
            raise RuntimeError(f"Unsupported Qwen4Exp placement: {placement}")
        dim = placement.dim if placement.dim >= 0 else placement.dim + len(indices)
        current = indices[dim]
        rank = coordinate[mesh_dim]
        num_chunks = device_mesh.size(mesh_dim)
        if isinstance(placement, _StridedShard):
            # A strided shard is a regular rank shard inside each of the
            # split_factor outer chunks.  Compose two regular shard offset
            # calculations instead of relying on the newer ALL-offset API.
            selected = []
            for split_index in range(placement.split_factor):
                outer_size, outer_offset = _local_shard_size_and_offset(
                    Shard, len(current), placement.split_factor, split_index
                )
                inner_size, inner_offset = _local_shard_size_and_offset(Shard, outer_size, num_chunks, rank)
                start = outer_offset + inner_offset
                selected.extend(current[start : start + inner_size])
        else:
            local_size, offset = _local_shard_size_and_offset(placement, len(current), num_chunks, rank)
            selected = [] if local_size == 0 else current[offset : offset + local_size]
        indices[dim] = selected
    return indices


def load_qwen4_exp_weights_sharded(model: torch.nn.Module, src_path: str, strict: bool = True) -> dict:
    """Load Qwen4Exp checkpoint data directly into wrapped local shards.

    The model must already have been built on meta, wrapped by FSDPTurbo and
    materialized with ``to_empty``.  Safetensors' slice API keeps both host
    memory and IO proportional to the local shard instead of the global tensor.
    """
    import glob
    import json
    import os

    import torch
    from safetensors import safe_open
    from torch.distributed.tensor import DTensor, distribute_tensor
    from torch.distributed.tensor.placement_types import _StridedShard

    if os.path.isdir(src_path):
        index_path = os.path.join(src_path, "model.safetensors.index.json")
        if os.path.exists(index_path):
            with open(index_path, encoding="utf-8") as f:
                weight_map = {key: os.path.join(src_path, shard) for key, shard in json.load(f)["weight_map"].items()}
        else:
            shards = sorted(glob.glob(os.path.join(src_path, "*.safetensors")))
            weight_map = {}
            for shard in shards:
                with safe_open(shard, framework="pt", device="cpu") as sf:
                    for key in sf.keys():
                        weight_map[key] = shard
    else:
        with safe_open(src_path, framework="pt", device="cpu") as sf:
            weight_map = {key: src_path for key in sf.keys()}

    state = model.state_dict()
    skipped_ngram = []
    missing_mtp = []
    missing = []
    targets = {}
    for target_key, target in state.items():
        # Both VP and non-VP PLE tables are materialized by their dedicated
        # loading pass from ngram_embedding.shard_* keys. Their config buffers
        # are also restored separately after to_empty().
        if target_key.endswith("ngram_embedding.weight"):
            prefix = target_key.removesuffix(".weight") + ".shard_"
            exported_table = target_key in weight_map or os.path.isfile(
                os.path.join(src_path, "ngram_shards", "meta.json")
            )
            if exported_table and not (
                os.path.isfile(os.path.join(src_path, "model.safetensors.index.json"))
                and any(key.startswith(prefix) for key in weight_map)
            ):
                raise ValueError(
                    "PLE HF initialization requires indexed ngram_embedding.shard_* weights; "
                    "whole-table/VP checkpoint exports are unsupported. Use --load for checkpoint resume."
                )
            skipped_ngram.append(target_key)
            continue

        source_key = target_key
        if source_key not in weight_map and target_key == "lm_head.weight":
            source_key = "model.language_model.embed_tokens.weight"
        if source_key not in weight_map:
            if target_key.startswith("mtp."):
                missing_mtp.append(target_key)
            else:
                missing.append(target_key)
            continue
        targets[target_key] = (source_key, target)

    if strict and missing:
        raise KeyError(f"Qwen4Exp checkpoint is missing {len(missing)} target keys: {missing[:20]}")

    if missing_mtp:
        # from_pretrained used to initialize MTP weights absent from the base
        # checkpoint. Initialize only their owning modules, and teach HF's
        # init.copy_ to shard plain tensors before copying into DTensors.
        from transformers import initialization as hf_init

        original_copy = hf_init.copy_

        def _dtensor_aware_copy(tensor, other):
            if isinstance(tensor, DTensor) and not isinstance(other, DTensor):
                other = distribute_tensor(other, tensor.device_mesh, tensor.placements)
            return original_copy(tensor, other)

        hf_init.copy_ = _dtensor_aware_copy
        try:
            module_names = dict.fromkeys(target_key.rsplit(".", 1)[0] for target_key in missing_mtp)
            for module_name in module_names:
                model._init_weights(model.get_submodule(module_name))
        finally:
            hf_init.copy_ = original_copy

    by_shard = {}
    for target_key, (source_key, target) in targets.items():
        by_shard.setdefault(weight_map[source_key], []).append((target_key, source_key, target))

    def _copy_indexed_slice(source_slice, local_tensor, indices):
        """Copy Cartesian products of contiguous source runs into a non-
        contiguous local shard."""
        import itertools

        runs_by_dim = []
        for dim_indices in indices:
            runs = []
            run_start = 0
            for pos in range(1, len(dim_indices) + 1):
                if pos == len(dim_indices) or dim_indices[pos] != dim_indices[pos - 1] + 1:
                    runs.append((dim_indices[run_start], dim_indices[pos - 1] + 1, run_start, pos))
                    run_start = pos
            runs_by_dim.append(runs)
        for runs in itertools.product(*runs_by_dim):
            source_region = tuple(slice(source_start, source_stop) for source_start, source_stop, _, _ in runs)
            local_region = tuple(slice(local_start, local_stop) for _, _, local_start, local_stop in runs)
            local_tensor[local_region].copy_(source_slice[source_region])

    loaded = 0
    mismatches = []
    with torch.no_grad():
        for shard, items in by_shard.items():
            with safe_open(shard, framework="pt", device="cpu") as sf:
                for target_key, source_key, target in items:
                    source_slice = sf.get_slice(source_key)
                    source_shape = tuple(source_slice.get_shape())
                    target_shape = tuple(target.shape)
                    if len(source_shape) != len(target_shape) or any(
                        source_dim < target_dim for source_dim, target_dim in zip(source_shape, target_shape)
                    ):
                        mismatches.append((source_key, source_shape, target_shape))
                        continue

                    if isinstance(target, DTensor) and any(
                        isinstance(placement, _StridedShard) for placement in target.placements
                    ):
                        local_tensor = target._local_tensor
                        indices = _compose_dtensor_local_indices(target.shape, target.device_mesh, target.placements)
                        if tuple(len(dim_indices) for dim_indices in indices) != tuple(local_tensor.shape):
                            raise RuntimeError(f"Qwen4Exp local index shape mismatch for {target_key}")
                        _copy_indexed_slice(source_slice, local_tensor, indices)
                    else:
                        if isinstance(target, DTensor):
                            from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

                            local_shape, global_offset = compute_local_shape_and_global_offset(
                                target_shape, target.device_mesh, target.placements
                            )
                            local_tensor = target._local_tensor
                            region = tuple(
                                slice(offset, offset + size) for offset, size in zip(global_offset, local_shape)
                            )
                        else:
                            local_tensor = target
                            region = tuple(slice(0, size) for size in target_shape)
                        value = source_slice[region] if region else source_slice[()]
                        if tuple(value.shape) != tuple(local_tensor.shape):
                            raise RuntimeError(
                                f"Qwen4Exp local slice shape mismatch for {target_key}: "
                                f"source {tuple(value.shape)}, target {tuple(local_tensor.shape)}"
                            )
                        local_tensor.copy_(value)
                    loaded += 1
                    if loaded % 100 == 0:
                        logger.info(f"[qwen4_exp] loaded {loaded}/{len(targets)} local weight shards")

    if mismatches:
        raise ValueError(f"Qwen4Exp incompatible checkpoint tensors: {mismatches[:20]}")
    logger.info(
        f"[qwen4_exp] sharded weights loaded: loaded={loaded} missing={len(missing)} "
        f"initialized_mtp={len(missing_mtp)} skipped_ngram={len(skipped_ngram)} mismatches=0"
    )
    return {
        "loaded": loaded,
        "missing": missing,
        "missing_mtp": missing_mtp,
        "skipped_ngram": skipped_ngram,
        "mismatches": mismatches,
    }


def _unpack_kimi_mxfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """E2M1, low nibble first, with one E8M0 exponent per 32 consecutive
    weights."""
    if packed.dtype != torch.uint8 or scale.dtype != torch.uint8 or packed.ndim != 2:
        raise ValueError("Kimi MXFP4 expects uint8 packed weights and E8M0 scales")
    if packed.shape[1] % 16 or scale.shape != (packed.shape[0], packed.shape[1] // 16) or torch.any(scale == 255):
        raise ValueError("Invalid Kimi MXFP4 block count or reserved E8M0 scale")
    # Decode one projection at a time on the host.
    magnitudes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    values = torch.cat((magnitudes, -magnitudes))
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(-1, 32)
    decoded = torch.ldexp(values[codes.long()], scale.reshape(-1, 1).int() - 127)
    return decoded.reshape(packed.shape[0], -1).to(torch.bfloat16)


def _read_kimi_expert_columns(
    read: Any, key: str, shape: tuple[int, int], start: int, stop: int, *, packed: bool
) -> torch.Tensor:
    """Read the local input columns of a HF [out, in] projection."""
    rows, width = shape
    if not packed:
        source = read(key)
        if tuple(source.get_shape()) != shape:
            raise ValueError(f"Invalid expert shape for {key}: expected {shape}")
        return source[:, start:stop]

    data = read(key + "_packed")
    scales = read(key + "_scale")
    if width % 32 or tuple(data.get_shape()) != (rows, width // 2) or tuple(scales.get_shape()) != (rows, width // 32):
        raise ValueError(f"Invalid MXFP4 expert shape for {key}: expected decoded shape {shape}")
    # One E8M0 scale covers 16 packed bytes. Decode only blocks intersecting this rank.
    first, end = start // 32, (stop + 31) // 32
    decoded = _unpack_kimi_mxfp4(data[:, first * 16 : end * 16], scales[:, first:end])
    return decoded[:, start - first * 32 : stop - first * 32]


def _copy_kimi_experts(
    name: str, local: torch.Tensor, offsets: tuple[int, ...], width: int, read: Any, index: dict[str, str]
) -> None:
    prefix, kind = name.rsplit(".", 1)
    # Grouped matmul stores [expert, in, out]. EP selects experts and EFSDP selects inputs.
    projections = {"gate_up_proj": ("w1", "w3"), "down_proj": ("w2",)}[kind]
    start = offsets[1]
    stop = start + local.shape[1]
    for expert, row in enumerate(local, start=offsets[0]):
        for projection, target in zip(projections, row.chunk(len(projections), dim=-1), strict=True):
            key = f"{prefix}.{expert}.{projection}.weight"
            weight = _read_kimi_expert_columns(
                read, key, (target.shape[1], width), start, stop, packed=key not in index
            )
            target.copy_(weight.T)


@torch.no_grad()
def load_kimi_k31_weights_sharded(model: torch.nn.Module, checkpoint: str) -> None:
    """Read local Kimi HF shards, including BF16 and packed MXFP4 expert
    projections."""
    from safetensors import safe_open
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

    root = Path(checkpoint)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    with ExitStack() as stack:
        files = {}

        def read(key: str) -> Any:
            shard = index[key]
            if shard not in files:
                files[shard] = stack.enter_context(safe_open(root / shard, framework="pt", device="cpu"))
            return files[shard].get_slice(key)

        # Include persistent buffers, excluding regenerated vision state such as time_weight.
        for name, param in model.state_dict(keep_vars=True).items():
            local = param
            offsets = (0,) * param.ndim
            if isinstance(param, DTensor):
                local = param.to_local()
                _, offsets = compute_local_shape_and_global_offset(param.shape, param.device_mesh, param.placements)
            if local.numel() == 0:
                continue
            if ".experts." in name and name not in index:
                if local.shape[2:] != param.shape[2:]:
                    raise ValueError("Kimi per-expert weights do not support output-axis sharding")
                _copy_kimi_experts(name, local, offsets, param.shape[1], read, index)
                continue
            source = read(name)
            shape = source.get_shape()
            # KDA checkpoints may pad the 96 decay heads to a 128-element tile.
            if name.endswith(".A_log") and shape == [128] and tuple(param.shape) == (96,):
                if torch.count_nonzero(source[96:]):
                    raise ValueError(f"Nonzero KDA padding in {name}")
            elif tuple(shape) != tuple(param.shape):
                raise ValueError(f"Invalid shape for {name}: {shape}, expected {param.shape}")
            slices = tuple(slice(start, start + size) for start, size in zip(offsets, local.shape, strict=True))
            local.copy_(source[slices])


def __ks(shard_path):
    from safetensors import safe_open

    with safe_open(shard_path, framework="pt", device="cpu") as sf:
        return list(sf.keys())


def load_deepseek_v4_model(
    model_path: str, torch_dtype: torch.dtype, move_to_device: bool = True, build_mode: str = "auto"
):
    """Build the reduced 4-layer/16-expert DeepSeek-V4 model.

    Load novamlx weights when ``model_path`` contains safetensors; otherwise
    keep random initialization.
    """
    import os

    import torch
    from fsdp_turbo.models.deepseek.deepseek_v4 import (
        build_deepseek_v4_model,
        build_deepseek_v4_model_args,
        build_deepseek_v4_model_meta,
        prepare_deepseek_v4_model_for_fsdp,
    )
    from transformers import AutoConfig
    from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config

    # Model shape is driven by <model_path>/config.json when present (restores
    # num_hidden_layers / n_routed_experts / compress_ratios / mlp_layer_types
    # per the FSDPTurbo adapter notes — e.g. a 5L/256E truncated profile);
    # otherwise fall back to the adapter's stock 4L/16E reference profile.
    model_args = None
    if model_path and os.path.isdir(model_path) and os.path.exists(os.path.join(model_path, "config.json")):
        hf_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        if isinstance(hf_config, DeepseekV4Config):
            model_args = hf_config
    if model_args is None:
        model_args = build_deepseek_v4_model_args()
    _mlt = getattr(model_args, "mlp_layer_types", None)
    if _mlt is not None and len(_mlt) != model_args.num_hidden_layers:
        raise ValueError(
            f"config inconsistency: mlp_layer_types length {len(_mlt)} != "
            f"num_hidden_layers {model_args.num_hidden_layers}"
        )
    logger.info(
        f"deepseek_v4 build profile: layers={model_args.num_hidden_layers} experts={model_args.n_routed_experts}"
    )
    has_weights = bool(
        model_path
        and os.path.isdir(model_path)
        and any(fname.endswith(".safetensors") for fname in os.listdir(model_path))
    )
    if build_mode != "full":
        # Default path: meta skeleton for every workload (random init or real
        # weights). Real weights are filled after the FSDP/EP wrap by
        # load_deepseek_v4_weights_sharded (per-rank local-shard reads);
        # "full" keeps the legacy whole-model CPU build + _pad_load_state.
        model = build_deepseek_v4_model_meta(model_args=model_args)
        model._built_on_meta = True
        if has_weights:
            model._weights_path = model_path
            model._weights_config = model_args
        logger.info(
            f"deepseek_v4 meta skeleton built: layers={model_args.num_hidden_layers} "
            f"experts={model_args.n_routed_experts} "
            f"{'real weights (sharded load after wrap)' if has_weights else 'random init'}"
        )
    else:
        model = build_deepseek_v4_model(model_args=model_args)  # BF16, stock official init
        if has_weights:
            state, stats = _pad_load_state(model, model_path, device="cpu", model_config=model_args)
            model.load_state_dict(state, strict=False)
            # DeepSeek-V4: hash-MoE token->expert map comes from the official
            # 256-expert world; clamp out-of-range expert ids to 1 (same behavior
            # as native train_with_weights.py's tid2eid clip) so the 16-expert
            # build stays valid when gathering experts.
            clamped = 0
            for bn, b in model.named_buffers():
                if bn.endswith("gate.tid2eid"):
                    over = b.data >= model_args.n_routed_experts
                    n_over = int(over.sum())
                    if n_over:
                        b.data[over] = 1
                        clamped += n_over
            logger.info(f"deepseek_v4 tid2eid clamped={clamped}")

            logger.info(
                f"deepseek_v4 real weights loaded: "
                f"loaded={stats['loaded']} packed={stats['packed']} "
                f"missing={len(stats['missing_final'])} extra_skipped={len(stats['skipped_extra'])}"
            )
            if stats.get("skipped_shape_mismatch"):
                logger.warning(f"deepseek_v4 shape mismatches: {stats['skipped_shape_mismatch']}")

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    else:
        import torch_npu  # noqa: F401

        device = torch.device("npu")
    return prepare_deepseek_v4_model_for_fsdp(
        model, device=device, parameter_dtype=torch_dtype, move_to_device=move_to_device
    )


def _is_qwen4_exp(hf_config) -> bool:
    """Qwen3.8-Flash-Next (qwen4_exp) detection — plain or composite config."""
    for candidate in (hf_config, getattr(hf_config, "text_config", None)):
        if getattr(candidate, "model_type", "") == "qwen4_exp":
            return True
    return False


def _is_kimi_k31(config: Any) -> bool:
    return getattr(config, "model_type", None) in ("kimi_k31", "kimi_k31_pro")


def uses_native_cp(hf_config) -> bool:
    """These models shard fused multimodal sequences inside the forward
    pass."""
    return _is_qwen4_exp(hf_config) or _is_kimi_k31(hf_config)


def _kimi_sft_options(optimizer_type: str) -> SFTModelOptions:
    # Frozen vision modules are sharded too. Keep expanded inputs on CPU and
    # let FSDPTurbo manage activation recomputation and DSA replay.
    return SFTModelOptions(
        requires_visual_alignment=True,
        post_process=False,
        enable_hf_checkpointing=False,
        configured_swap=optimizer_type == "AdamWSwap",
        use_supervised_projection=True,
    )


def _is_deepseek_v4(hf_config) -> bool:
    """DeepSeek-V4 (deepseek_v4) detection — plain or composite config."""
    for candidate in (hf_config, getattr(hf_config, "text_config", None)):
        if getattr(candidate, "model_type", "") == "deepseek_v4":
            return True
    return False


def _is_deepseek_v41(hf_config: Any) -> bool:
    """V4.1 SFT requires the composite text and vision config."""
    return getattr(hf_config, "model_type", None) == "deepseek_v41"


def resolve_flops_config(model: torch.nn.Module, hf_config: Any) -> Any:
    """Use the native backbone actually built, without changing the checkpoint config."""
    if not _is_deepseek_v41(hf_config):
        return hf_config
    from copy import copy

    active = model.model_args
    if active.n_layers == hf_config.text_config.num_hidden_layers:
        return hf_config
    config = copy(hf_config)
    text = config.text_config = copy(hf_config.text_config)
    text.num_hidden_layers = active.n_layers
    text.compress_ratios = active.compress_ratios
    text.kv_source_layer_ids = active.kv_source_layers
    text.index_source_layer_ids = active.index_source_layers
    text.candidate_source_layer_id = active.candidate_source_layer
    text.engram_layer_ids = active.engram_layer_ids
    return config


def _apply_param_freeze(model: torch.nn.Module, args: Namespace) -> None:
    """Apply parameter freeze regexes to HF names before FSDP2 sharding.

    FSDP2 shards parameters individually, but ``requires_grad`` must be settled
    before gradient machinery is built.
    """
    only_train = args.only_train_params_name_list
    freeze = args.freeze_params_name_list
    if not only_train and not freeze:
        return

    if only_train:
        for name, param in model.named_parameters():
            param.requires_grad = False
            for pattern in only_train:
                if re.search(pattern, name):
                    param.requires_grad = True
                    break
    if freeze:
        for name, param in model.named_parameters():
            for pattern in freeze:
                if re.search(pattern, name):
                    param.requires_grad = False
                    break

    trainable = [name for name, param in model.named_parameters() if param.requires_grad]
    frozen = [name for name, param in model.named_parameters() if not param.requires_grad]
    logger.info(
        f"[fsdp_turbo] param freeze applied (only-train patterns={only_train or []}, "
        f"freeze patterns={freeze or []}): {len(frozen)} frozen / {len(trainable)} trainable "
        f"params; frozen sample: {frozen[:5]}"
    )


def _exclude_frozen_visual_from_fsdp(model: torch.nn.Module, fsdp_plan: Any) -> bool:
    """Keep optional, fully frozen vision forwards free of FSDP collectives."""
    visual = getattr(getattr(model, "model", None), "visual", None)
    if visual is None or any(param.requires_grad for param in visual.parameters()):
        return False
    ignored_modules = list(fsdp_plan.ignored_modules or [])
    for pattern in ("model.visual", "model.visual.*"):
        if pattern not in ignored_modules:
            ignored_modules.append(pattern)
    fsdp_plan.ignored_modules = ignored_modules
    return True


def _bucket_freeze_state(seen: int, frozen_count: int) -> bool | None:
    """Map a counted parameter bucket to fully frozen / trainable / partial.

    Returns True when every parameter is frozen, False when none is (or the
    bucket is empty), and None when the bucket mixes both — whole-bucket
    scoring cannot price that mix.
    """
    if seen == 0 or frozen_count == 0:
        return False
    return True if frozen_count == seen else None


def _resolved_vision_freeze_state(model: torch.nn.Module) -> tuple[bool | None, bool | None] | None:
    """Aggregate the visual subtree's actual freeze scopes after the policy.

    Each scope is True (fully frozen), False (fully trainable), or None
    (partially frozen). The tower scope covers the patch embedding, position
    embedding and ViT blocks; the projection scope covers the merger and the
    deepstack mergers — the same boundary the estimator's independent
    tower/merger accounting scores, and the one Megatron splits on. The Qwen3.8
    MFU estimator scores whole scopes only, so partial scopes must refuse the
    estimate instead of over- or under-counting. Freeze regex semantics —
    including negative lookaheads that keep single weights trainable — cannot
    be reconstructed from name probes, so the post-freeze ``requires_grad``
    state is the authoritative certification. Returns None when the model has
    no visual parameters.
    """
    visual = getattr(getattr(model, "model", None), "visual", None)
    if visual is None:
        return None
    tower_seen = tower_frozen = 0
    projection_seen = projection_frozen = 0
    for name, param in visual.named_parameters():
        frozen = not param.requires_grad
        if name.startswith(("merger.", "deepstack_merger_list.")):
            projection_seen += 1
            projection_frozen += frozen
        else:
            tower_seen += 1
            tower_frozen += frozen
    if not tower_seen and not projection_seen:
        return None
    return (_bucket_freeze_state(tower_seen, tower_frozen), _bucket_freeze_state(projection_seen, projection_frozen))


def _resolved_ple_freeze_state(model: torch.nn.Module) -> tuple[bool | None, bool | None] | None:
    """Aggregate the PLE parameters' actual freeze state after the build.

    Each bucket is True (fully frozen), False (fully trainable), or None
    (partially frozen — e.g. the force-frozen lookup plus a regex that freezes
    only ``key_proj``). The Qwen3.8 MFU estimator scores whole buckets only, so
    a partial bucket must refuse the estimate instead of collapsing it to the
    trainable side and over-counting the frozen weights' backward work. The
    non-VP build materializes the CPU n-gram lookup table with a forced freeze,
    so the freeze regexes do not describe it; the built parameters are the
    authoritative state. Returns None when the model has no PLE parameters.
    """
    lookup_seen = lookup_frozen = 0
    projection_seen = projection_frozen = 0
    for name, param in model.named_parameters():
        if ".ple." not in name:
            continue
        frozen = not param.requires_grad
        if name.endswith("ple_embedding.ngram_embedding.weight"):
            lookup_seen += 1
            lookup_frozen += frozen
        else:
            projection_seen += 1
            projection_frozen += frozen
    if not lookup_seen and not projection_seen:
        return None
    return (_bucket_freeze_state(lookup_seen, lookup_frozen), _bucket_freeze_state(projection_seen, projection_frozen))


def _patch_router_precision(model: torch.nn.Module) -> int:
    """Patch the Qwen4 Exp routers to FP32 in every training mode.

    Megatron trains an FP32 router, and a BF16 one flips near-tie top-k expert
    routing, which spikes the GRPO recompute-vs-rollout ratios. The choice is
    mode-independent on purpose: an SFT-trained checkpoint must not change
    routing behavior when RL continues from it, and enabling routing replay
    must not change the router precision either. ``RELAX_SFT_ROUTER_FP32`` (the
    name predates the RL use; routing replay already requires it) stays the off
    switch. Returns the number of patched routers.
    """
    if not Envs.RELAX_SFT_ROUTER_FP32:
        return 0
    return enable_qwen4_router_fp32(model)


def _apply_mtp_detach_paths(text_cfg: Any, turbo_config: Any, *, policy_gradient: bool) -> None:
    """Forward MTP detach flags onto the built text config.

    Policy-gradient loss paths (RL) force Megatron's default
    ``--mtp-detach-paths`` (embedding, backbone, lm-head): the draft head
    trains on its own, so the MTP loss leaves the policy gradient untouched
    when ``mtp_loss_scaling_factor`` pulls it in. SFT keeps the model default,
    and explicit ``turbo_config.model`` flags override both.
    """
    if policy_gradient:
        text_cfg.mtp_detach_embedding = True
        text_cfg.mtp_detach_backbone = True
        text_cfg.mtp_detach_lm_head = True
    for _flag in ("mtp_detach_embedding", "mtp_detach_backbone", "mtp_detach_lm_head"):
        if hasattr(turbo_config.model, _flag):
            setattr(text_cfg, _flag, bool(getattr(turbo_config.model, _flag)))


def _resolved_mtp_estimation_state(model: torch.nn.Module, mtp_loss_scaling: float | None) -> dict:
    """Build the MFU estimator's MTP recipe from the actual training mode.

    SFT, packed GRPO and unpacked GRPO training all supply labels to the MTP
    head whenever a loss scaling is configured. Detach switches are read from
    the built text config (fsdp_turbo forwards ``turbo_config.model.mtp_detach_*``
    there), matching the detach behavior the built model actually applies.
    """
    config = getattr(model, "config", None)
    text_cfg = getattr(config, "text_config", None) or config
    depth = int(getattr(text_cfg, "mtp_num_layers", 0) or 0)
    detach_paths = tuple(
        path
        for path, flag in (
            ("embedding", "mtp_detach_embedding"),
            ("backbone", "mtp_detach_backbone"),
            ("lm-head", "mtp_detach_lm_head"),
        )
        if getattr(text_cfg, flag, False)
    )
    enable = depth > 0 and bool(mtp_loss_scaling)
    return {
        "enable_mtp_training": enable,
        "mtp_num_layers": depth if enable else 0,
        "mtp_detach_paths": detach_paths,
    }


def _materialize_frozen_visual(model: torch.nn.Module, fsdp_plan: Any, master_dtype: torch.dtype) -> None:
    """Place ignored vision weights on the compute device after checkpoint
    load."""
    from fsdp_turbo.utils.dtype import get_dtype

    visual = model.get_submodule("model.visual")
    if any(param.requires_grad for param in visual.parameters()):
        raise RuntimeError("Replicated vision weights must be fully frozen.")
    compute_dtype = get_dtype(fsdp_plan.param_dtype) if fsdp_plan.param_dtype else master_dtype
    visual.to(device=make_current_torch_device(), dtype=compute_dtype)
    logger.info("[qwen4_exp] fully frozen visual replicated on compute device, excluded from FSDP collectives")


def _pin_fp_state_to_compute_dtype(model: torch.nn.Module, turbo_config, master_dtype: torch.dtype) -> None:
    """Pin floating-point buffers to the FSDP2 compute dtype.

    FSDP2 mixed precision re-casts managed parameters only; buffers retain the
    master dtype. Managed parameters must keep a uniform original dtype, so
    they are not pinned here. Qwen4 text rotary frequencies stay in FP32 by
    default; visual frequencies follow Megatron's BF16 path.
    """
    from fsdp_turbo.utils.dtype import get_dtype

    fsdp_plan = getattr(getattr(turbo_config, "distributed", None), "fsdp_plan", None)
    param_dtype_str = getattr(fsdp_plan, "param_dtype", None) if fsdp_plan is not None else None
    compute_dtype = get_dtype(param_dtype_str) if param_dtype_str else None
    if compute_dtype is None or compute_dtype == master_dtype:
        return

    rotary_buffer_ids = set()
    if Envs.RELAX_SFT_ROPE_FP32:
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextRotaryEmbedding

        for module in model.modules():
            if isinstance(module, Qwen4ExpTextRotaryEmbedding):
                rotary_buffer_ids.update(id(buffer) for buffer in module.buffers(recurse=False))

    pinned_buffers = []
    preserved_rotary_buffers = []
    for name, buffer in model.named_buffers():
        if id(buffer) in rotary_buffer_ids:
            buffer.data = buffer.data.float()
            preserved_rotary_buffers.append(name)
            continue
        if buffer is not None and buffer.is_floating_point() and buffer.dtype != compute_dtype:
            buffer.data = buffer.data.to(compute_dtype)
            pinned_buffers.append(name)

    logger.info(
        f"[fsdp_turbo] master dtype {master_dtype} != compute dtype {compute_dtype}: pinned "
        f"{len(pinned_buffers)} floating-point buffers (sample: {pinned_buffers[:5]}) to {compute_dtype}"
    )
    if preserved_rotary_buffers:
        logger.info(f"[SFT RoPE FP32] preserved frequency buffers: {preserved_rotary_buffers}")


def _pin_ngram_tables_to_bf16(model: torch.nn.Module) -> None:
    """Re-pin CPU-offloaded PLE n-gram tables to bf16 after materialization.

    Shared-memory loading can give non-source ranks the fp32 placeholder dtype;
    these frozen FSDP-ignored tables must not promote activations.
    """
    from fsdp_turbo.models.qwen.modeling_qwen4_exp import Qwen4ExpTextNGramEmbedding

    fixed = []
    for name, module in model.named_modules():
        if not isinstance(module, Qwen4ExpTextNGramEmbedding):
            continue
        weight = module.ngram_embedding.weight
        if weight is not None and weight.is_floating_point() and weight.dtype != torch.bfloat16:
            module.ngram_embedding.weight.data = weight.data.to(torch.bfloat16)
            fixed.append(f"{name} ({weight.dtype} -> torch.bfloat16)")
    if fixed:
        logger.warning(f"[fsdp_turbo] n-gram table dtype re-pinned after materialize: {fixed}")


def _megatron_qwen4_exp_vision_rope_forward(
    module: torch.nn.Module,
    position_ids: torch.Tensor,
    new_position_ids: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Use BF16 angle products and FP32 trig inputs, matching Megatron."""
    if new_position_ids is not None:
        position_ids = new_position_ids
    angles = (position_ids.unsqueeze(-1) * module.inv_freq).flatten(1).float()
    with torch.autocast(device_type=angles.device.type, enabled=False):
        emb = torch.cat((angles, angles), dim=-1)
        module._megatron_position_embeddings = (emb.cos(), emb.sin())
    if new_position_ids is not None:
        return module._megatron_position_embeddings
    return angles


def _make_megatron_qwen4_exp_vision_block_hook(rotary_pos_emb: torch.nn.Module) -> Callable:
    def _hook(_module, args, kwargs):
        kwargs["position_embeddings"] = rotary_pos_emb._megatron_position_embeddings
        return args, kwargs

    return _hook


class _MegatronQwen4ExpRowParallelLinear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input_: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        group,
    ) -> torch.Tensor:
        ctx.save_for_backward(input_, weight, bias)
        tp_rank = dist.get_rank(group=group)
        shard_size = weight.shape[1] // dist.get_world_size(group=group)
        input_shard = input_.narrow(-1, tp_rank * shard_size, shard_size)
        weight_shard = weight.narrow(1, tp_rank * shard_size, shard_size)
        output = torch.matmul(input_shard, weight_shard.t()).contiguous()
        dist.all_reduce(output, op=dist.ReduceOp.SUM, group=group)
        output = output + bias if bias is not None else output
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        input_, weight, bias = ctx.saved_tensors
        grad_input = torch.matmul(grad_output, weight) if ctx.needs_input_grad[0] else None
        grad_weight = None
        if ctx.needs_input_grad[1]:
            grad_weight = torch.matmul(
                grad_output.reshape(-1, grad_output.shape[-1]).t(), input_.reshape(-1, input_.shape[-1])
            )
        grad_bias = grad_output.reshape(-1, grad_output.shape[-1]).sum(0) if bias is not None else None
        return grad_input, grad_weight, grad_bias, None


def _megatron_qwen4_exp_vision_row_parallel_forward(module: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
    return _MegatronQwen4ExpRowParallelLinear.apply(
        input_,
        module.weight,
        module.bias,
        module._megatron_tp_group,
    )


def _megatron_qwen4_exp_vision_column_parallel_forward(module: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
    """Match Megatron's per-TP-rank output-channel GEMM geometry."""
    tp_size = dist.get_world_size(group=module._megatron_tp_group)
    shard_size = module.weight.shape[0] // tp_size
    outputs = []
    for tp_rank in range(tp_size):
        start = tp_rank * shard_size
        weight_shard = module.weight.narrow(0, start, shard_size)
        output = torch.matmul(input_, weight_shard.t())
        if module.bias is not None:
            output = output + module.bias.narrow(0, start, shard_size)
        outputs.append(output)
    return torch.cat(outputs, dim=-1)


def _restore_qwen4_exp_nonpersistent_buffers(model: torch.nn.Module, device: str) -> None:
    """Recompute rotary buffers discarded by meta construction/to_empty()."""
    from fsdp_turbo.distributed.parallel_state import get_parallel_state
    from transformers.models.qwen4_exp.modeling_qwen4_exp import (
        Qwen4ExpTextRotaryEmbedding,
        Qwen4ExpVisionModel,
        Qwen4ExpVisionRotaryEmbedding,
    )

    restored = []
    for name, module in model.named_modules():
        if isinstance(module, Qwen4ExpTextRotaryEmbedding):
            with torch.device("cpu"):
                reference = Qwen4ExpTextRotaryEmbedding(module.config)
        elif isinstance(module, Qwen4ExpVisionRotaryEmbedding):
            if hasattr(module, "config"):
                reference = Qwen4ExpVisionRotaryEmbedding(module.config)
            else:
                reference = Qwen4ExpVisionRotaryEmbedding(module.dim, module.theta)
        else:
            continue
        for buffer_name, buffer in module.named_buffers(recurse=False):
            source = getattr(reference, buffer_name, None)
            if source is not None:
                if isinstance(module, Qwen4ExpVisionRotaryEmbedding) and buffer_name == "inv_freq":
                    buffer.data = source.to(device=buffer.device, dtype=torch.bfloat16)
                elif (
                    Envs.RELAX_SFT_ROPE_FP32
                    and isinstance(module, Qwen4ExpTextRotaryEmbedding)
                    and buffer_name in ("inv_freq", "original_inv_freq")
                ):
                    # Widening an already rounded BF16 buffer cannot recover
                    # its frequencies. Rebuild from the FP32 reference instead.
                    buffer.data = source.to(device=buffer.device, dtype=torch.float32)
                else:
                    buffer.data.copy_(source.to(dtype=buffer.dtype))
        if isinstance(module, Qwen4ExpVisionRotaryEmbedding):
            module.forward = types.MethodType(_megatron_qwen4_exp_vision_rope_forward, module)
        # CPU offload keeps FSDP master params on CPU, but non-persistent
        # compute buffers must follow position_ids onto the accelerator.
        module.to(torch.device(device))
        restored.append(name)
    parallel_state = get_parallel_state()
    from .data_parallel import vision_tensor_parallel_group

    # FSDP ranks now consume different images. Reducing vision outputs over
    # FSDP/arbitrary contiguous groups would mix unrelated samples together.
    tp_group = vision_tensor_parallel_group(parallel_state)
    for module in model.modules():
        if isinstance(module, Qwen4ExpVisionModel):
            rotary = module.rotary_emb if hasattr(module, "rotary_emb") else module.rotary_pos_emb
            for block in module.blocks:
                block.register_forward_pre_hook(_make_megatron_qwen4_exp_vision_block_hook(rotary), with_kwargs=True)
                if tp_group is not None:
                    block.attn.proj._megatron_tp_group = tp_group
                    block.attn.proj.forward = types.MethodType(
                        _megatron_qwen4_exp_vision_row_parallel_forward, block.attn.proj
                    )
                    block.mlp.linear_fc1._megatron_tp_group = tp_group
                    block.mlp.linear_fc1.forward = types.MethodType(
                        _megatron_qwen4_exp_vision_column_parallel_forward, block.mlp.linear_fc1
                    )
                    block.mlp.linear_fc2._megatron_tp_group = tp_group
                    block.mlp.linear_fc2.forward = types.MethodType(
                        _megatron_qwen4_exp_vision_row_parallel_forward, block.mlp.linear_fc2
                    )
            if tp_group is not None:
                module.merger.linear_fc2._megatron_tp_group = tp_group
                module.merger.linear_fc2.forward = types.MethodType(
                    _megatron_qwen4_exp_vision_row_parallel_forward, module.merger.linear_fc2
                )
    logger.info(f"[qwen4_exp] restored non-persistent rotary buffers on {len(restored)} modules")


def _configure_qwen4_forward_prefetch(model: torch.nn.Module, distributed: Any) -> None:
    """Keep the optional vision tower off Qwen's text prefetch path."""
    plan = distributed.fsdp_plan
    if not plan.num_to_forward_prefetch or plan.prefetch_modules is not None:
        return

    from fsdp_turbo.distributed.fully_shard_parallel import fully_shard_parallel as fsp

    # Turbo already shards children first and assigns experts to their nearest layer.
    # Reuse its grouping after wrapping, leaving backward prefetch and its hooks intact.
    ignored, _ = fsp.get_ignored_modules(model, plan)
    modules = fsp.get_fsdp_modules(model, plan, ignored)
    order = fsp.get_prefetch_order(model, modules, plan)
    shards = dict.fromkeys(unit for _, unit in fsp._post_order_traverse(model) if unit in modules)
    units = fsp.get_layer_prefetch_units(model, order, shards, distributed.ep_plan)

    visual = getattr(model.model, "visual", None)
    vision = set(visual.modules()) if visual is not None else set()
    # Qwen looks up embeddings before calling the language model. Each tower
    # starts its own prefetches only when it runs.
    first = (model.model, model.model.get_input_embeddings())
    text = list(dict.fromkeys(unit for unit in (*first, *order) if unit in units and unit not in vision))
    forward = replace(plan, num_to_backward_prefetch=0, backward_prefetch_on_moe_input=False)
    fsp.set_modules_to_prefetch(forward, [unit for unit in order if unit in vision], [], units)
    fsp.set_modules_to_prefetch(forward, text, [], units)


def _build_qwen4_exp_turbo(args, turbo_config, torch_dtype):
    """Build and wrap Qwen3.8-Flash-Next with fsdp_turbo's consolidated
    modeling.

    Nested parent/child ``apply_modules`` require post-order sharding so
    children are sharded before parents.
    """
    if turbo_config.relax_performance.use_packing and not turbo_config.memory.chunk_loss:
        raise ValueError("Qwen4-Exp document packing requires memory.chunk_loss=true")

    from fsdp_turbo.fsdp_turbo import FSDPTurbo
    from fsdp_turbo.models.qwen.modeling_qwen4_exp import Qwen4ExpForConditionalGeneration
    from fsdp_turbo.utils.model import convert_model_dtype, set_num_hidden_layers
    from transformers import AutoConfig

    model_path = args.hf_checkpoint
    model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)

    for cfg in (
        model_config,
        getattr(model_config, "text_config", None),
        getattr(model_config, "vision_config", None),
    ):
        if cfg is not None:
            cfg._attn_implementation = "sdpa"

    # Keep stock SDPA numerics in the vision tower under a dedicated registry name.
    if model_config.vision_config is not None:
        from transformers.integrations.sdpa_attention import sdpa_attention_forward as _orig_sdpa_attention
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as _ATTN_REGISTRY

        def _vision_attention_local(*args, **kwargs):
            return _orig_sdpa_attention(*args, **kwargs)

        _ATTN_REGISTRY.register("sdpa_vision", _vision_attention_local)
        model_config.vision_config._attn_implementation = "sdpa_vision"

    set_num_hidden_layers(model_config, getattr(turbo_config.model, "num_hidden_layers", None))

    text_cfg = getattr(model_config, "text_config", model_config)
    vision_cfg = getattr(model_config, "vision_config", None)
    ple_layer_ids = getattr(turbo_config.model, "ple_layer_ids", None)
    if ple_layer_ids is not None:
        text_cfg.ple_layer_ids = list(ple_layer_ids)
        if not text_cfg.ple_layer_ids:
            text_cfg.number_of_conv_states = 1
        logger.info(f"[qwen4_exp] PLE layer override: {text_cfg.ple_layer_ids}")
    text_cfg.gdn_implementation = "triton"
    text_cfg.causal_conv1d_implementation = "triton"
    text_cfg.qsa_implementation = "triton"
    text_cfg.skip_gdn_recompute = True
    text_cfg.skip_flash_attn_recompute = True
    if vision_cfg is not None:
        vision_cfg.skip_flash_attn_recompute = True
    text_cfg.use_grouped_expert_matmul = True
    text_cfg._experts_implementation = "eager"
    model_config._experts_implementation = "eager"
    # Start with an empty PLE table. VP materializes and shards it before wrapping;
    # otherwise materialize frozen CPU weights after wrapping.
    vp_enabled = getattr(turbo_config.distributed, "vp_plan", None) is not None
    text_cfg.ple_embedding_on_cpu = True
    text_cfg._ngram_hf_dir = model_path
    # Allow functional and smoke tests to shrink the PLE table deterministically.
    ngram_vocab_size_base = os.environ.get("NGRAM_VOCAB_SIZE_BASE", "").strip()
    if ngram_vocab_size_base:
        text_cfg.ngram_vocab_size_base = int(ngram_vocab_size_base)
        if text_cfg.ngram_vocab_size_base <= 0:
            raise ValueError(f"Invalid NGRAM_VOCAB_SIZE_BASE='{ngram_vocab_size_base}'.")
    text_cfg.enable_chunk_loss = getattr(turbo_config.memory, "chunk_loss", False)
    text_cfg.sft_chunk_rows = turbo_config.memory.chunk_loss_size if text_cfg.enable_chunk_loss else 0
    text_cfg.enable_dynamic_chunk_loss = False
    text_cfg.enable_ep_balance = False
    text_cfg.max_dup_experts_num = 2
    text_cfg.mtp_num_layers = int(getattr(turbo_config.model, "mtp_num_layers", 0) or 0)
    # The loss code that will run: policy-gradient (RL) losses detach the MTP
    # draft head from the policy graph by default; SFT keeps the model default.
    _apply_mtp_detach_paths(text_cfg, turbo_config, policy_gradient=not is_sft_mode(args))

    from .performance import attention_recompute_policy, configure_model, install_model_optimizations

    performance_options = configure_model(turbo_config, text_cfg)
    if not is_sft_mode(args) and performance_options.moe_implementation == "megamoe":
        raise ValueError(
            "MegaMoE is only validated with the SFT loss path; the RL log-prob and "
            "policy forwards are not wired for it yet. Disable it for RL runs until "
            "RL support lands."
        )

    # Build only the meta skeleton here.  Materializing a complete model in
    # every rank before FSDP wrapping causes a ranks x full-model host-memory
    # peak, especially with fp32 master weights.
    with torch.device("meta"):
        model = Qwen4ExpForConditionalGeneration(model_config)
    patched_routers = _patch_router_precision(model)
    logger.info(f"[qwen4_exp] router precision: fp32={Envs.RELAX_SFT_ROUTER_FP32} patched_modules={patched_routers}")
    install_model_optimizations(model, turbo_config, performance_options)
    if turbo_config.relax_performance.use_packing:
        from .packed_model import prepare_packing

        prepare_packing(model)
    convert_model_dtype(model, turbo_config.model.torch_dtype)

    from fsdp_turbo.models.qwen.modeling_qwen4_exp import restore_ngram_integer_buffers

    restore_ngram_integer_buffers(model)

    _pin_fp_state_to_compute_dtype(model, turbo_config, torch_dtype)
    _apply_param_freeze(model, args)
    frozen_visual_replica = _exclude_frozen_visual_from_fsdp(model, turbo_config.distributed.fsdp_plan)
    vision_freeze_state = _resolved_vision_freeze_state(model)

    # Clear the default ParallelState created by from_pretrained so FSDPTurbo uses the real plan.
    from fsdp_turbo.distributed.parallel_state import ParallelState, Singleton

    Singleton._instances.pop(ParallelState, None)

    if vp_enabled:
        # Materialize the trainable table before VP shards its local slice onto the accelerator.
        from fsdp_turbo.models.qwen.modeling_qwen4_exp import materialize_ngram_embedding_on_cpu

        materialize_ngram_embedding_on_cpu(model, dtype=torch.bfloat16, hf_dir=model_path, freeze=False)
    with attention_recompute_policy(turbo_config, performance_options):
        turbo = FSDPTurbo(config=turbo_config, model=model)
    _configure_qwen4_forward_prefetch(turbo.model, turbo_config.distributed)

    if performance_options.token_chunk_size:
        from .performance_ops.token_chunks import initialize_token_distribution

        initialize_token_distribution(turbo)
    if performance_options.vision_load_balance:
        from .performance_ops.vision import initialize_vision_distribution

        initialize_vision_distribution(turbo)

    if vision_freeze_state is not None:
        # Post-freeze vision scopes for the MFU estimator: freeze regex
        # semantics (e.g. negative lookaheads) cannot be reconstructed from
        # name probes, so the estimator certifies from this actual state.
        model.vision_freeze_state = vision_freeze_state

    # Materialize meta shards without replacing the already loaded VP table.
    # Restore non-persistent buffers separately because checkpoints omit them.
    turbo.model._apply(lambda tensor: torch.empty_like(tensor, device="cpu") if tensor.is_meta else tensor)
    _restore_qwen4_exp_nonpersistent_buffers(turbo.model, device="npu")
    load_qwen4_exp_weights_sharded(turbo.model, model_path)
    restore_ngram_integer_buffers(turbo.model)
    # The large ngram table stays on its configured CPU/VP path; only the small
    # hashing buffers participate in NPU integer arithmetic.  Restore them
    # after checkpoint loading so config-derived values cannot be overwritten.
    ngram_hash_buffer_names = {"layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"}
    for name, buffer in turbo.model.named_buffers():
        if name.rsplit(".", 1)[-1] in ngram_hash_buffer_names:
            buffer.data = buffer.data.to(torch.device("npu"))
    _pin_fp_state_to_compute_dtype(turbo.model, turbo_config, torch_dtype)
    # FSDP CPU offload requires master params to stay on CPU through lazy init;
    # the param group moves them to the compute device during forward.  Without
    # offload, mirror the dsv4 meta-loading path and materialize on NPU now.
    if not getattr(turbo_config.distributed.fsdp_plan, "cpu_offload", False):
        turbo.model.to(torch.device("npu"))

    if frozen_visual_replica:
        _materialize_frozen_visual(turbo.model, turbo_config.distributed.fsdp_plan, torch_dtype)

    # Without VP, materialize frozen tables after model weights leave CPU memory.
    if not vp_enabled:
        from fsdp_turbo.models.qwen.modeling_qwen4_exp import materialize_ngram_embedding_on_cpu

        materialize_ngram_embedding_on_cpu(turbo, dtype=torch.bfloat16, hf_dir=model_path, freeze=True)
        _pin_ngram_tables_to_bf16(turbo)

    ple_freeze_state = _resolved_ple_freeze_state(turbo.model)
    if ple_freeze_state is not None:
        # Post-build PLE state for the MFU estimator: without VP the build
        # force-freezes the n-gram lookup table regardless of the freeze
        # regexes, so the estimator certifies from this actual state.
        turbo.model.ple_freeze_state = ple_freeze_state

    logger.info("[qwen4_exp] meta model materialized with local shards and wrapped by FSDPTurbo")
    return turbo


def _select_kimi_offloaded_experts(model: torch.nn.Module, count: int) -> list[torch.nn.Module]:
    """Select the last MoE layers, whose gradients arrive first during
    backward."""
    if not count:
        return []
    experts = [
        layer.block_sparse_moe.experts
        for layer in model.language_model.model.layers
        if hasattr(getattr(layer, "block_sparse_moe", None), "experts")
    ]
    if not 0 < count <= len(experts):
        raise ValueError(f"Expected at most {len(experts)} offloaded MoE layers, got {count}")
    selected = experts[-count:]
    for module in selected:
        module._relax_offload_expert = True
    return selected


def _build_kimi_k31_turbo(args: Namespace, config: Any, dtype: torch.dtype) -> torch.nn.Module:
    """Build Kimi on meta and materialize local shards after FSDP wrapping."""
    parallel = config.distributed
    if not is_sft_mode(args) or args.micro_batch_size != 1:
        raise ValueError("Kimi K3.1 Pro on FSDPTurbo requires SFT with --micro-batch-size 1")
    if config.relax_performance.use_packing or config.relax_performance.uses_global_sft_plan:
        raise ValueError("Kimi SFT does not support packing or global SFT scheduling")
    if parallel.tensor_parallel_size != 1 or config.memory.chunk_loss:
        raise ValueError("Kimi K3.1 Pro requires TP=1 and chunk_loss=false")
    cp = parallel.ulysses_parallel_size
    if cp > 1 and (config.model.dsa_implementation != "ascendc" or parallel.cp_plan.ulysses_function_patches):
        raise ValueError("Kimi Ulysses requires AscendC DSA and an empty ulysses_function_patches list")
    options = config.model
    if options.skip_weight_load or options.mtp_num_layers:
        raise ValueError("Kimi SFT requires pretrained weights and MTP disabled")

    efsdp = parallel.expert_fully_shard_parallel_size
    if efsdp < 1:
        raise ValueError("Kimi expert_fully_shard_parallel_size must be positive")
    if efsdp > 1 and parallel.expert_parallel_size <= 1:
        raise ValueError("Kimi Expert FSDP requires expert_parallel_size > 1")
    if not hasattr(config.ops, "chunk_kda"):
        raise ValueError("Kimi requires the Relax NPU Turbo image described in configs/turbo_config/kimi_k31_pro.md")

    from fsdp_turbo.fsdp_turbo import FSDPTurbo
    from fsdp_turbo.memory.recompute.recompute import register_replay_context
    from fsdp_turbo.models.kimi.kimi_k31_pro.adapter import (
        KimiK31ProTrainingModel,
        kimi_k31_pro_dsa_loss_replay_context,
    )
    from fsdp_turbo.models.kimi.kimi_k31_pro.configuration_kimi_k31_pro import KimiK31ProConfig
    from fsdp_turbo.models.kimi.kimi_k31_pro.modeling_kimi_k31_pro import get_1d_sincos_pos_embed
    from fsdp_turbo.ops import set_ops_backend_config
    from fsdp_turbo.utils.model import convert_model_dtype, set_attn_implementation

    architecture = KimiK31ProConfig.from_pretrained(args.hf_checkpoint)
    text = architecture.text_config
    if not text.dsa_config or options.num_hidden_layers not in (None, text.num_hidden_layers):
        raise ValueError("Use a Kimi K3.1 Pro checkpoint with a matching KDA/DSA layer layout")
    # Native FSDP shards dimension 1 of both grouped expert matrices evenly.
    expert_width = getattr(text, "routed_expert_hidden_size", None) or text.hidden_size
    if efsdp > 1 and (expert_width % efsdp or text.moe_intermediate_size % efsdp):
        raise ValueError(f"Expert FSDP {efsdp} must divide both {expert_width} and {text.moe_intermediate_size}")
    for component in (architecture, text):
        component.__dict__.pop("quantization_config", None)
        component.use_cache = False
    set_attn_implementation(architecture, options.attn_implementation)
    text.dsa_config["implementation"] = options.dsa_implementation
    text.use_grouped_expert_matmul = getattr(options, "use_grouped_expert_matmul", True)
    text.skip_kda_recompute = getattr(options, "skip_kda_recompute", True)
    text.attn_res_implementation = getattr(options, "attn_res_implementation", "auto")
    set_ops_backend_config(config.ops)
    register_replay_context(kimi_k31_pro_dsa_loss_replay_context)
    with torch.device("meta"):
        model = KimiK31ProTrainingModel(architecture)
    model.tie_weights()
    convert_model_dtype(model, dtype)
    _apply_param_freeze(model, args)
    if any(p.requires_grad for name, p in model.named_parameters() if ".self_attn.indexer." in name):
        raise ValueError("Kimi CE-only SFT requires freezing the DSA indexer")
    count = config.relax_performance.kimi_offload_expert_layers
    if count and (
        parallel.fsdp_plan.cpu_offload
        or parallel.fsdp_plan.fsdp_implementation != "native"
        or efsdp <= 1
        or config.optimizer.optimizer_type != "AdamWSwap"
    ):
        raise ValueError("Partial expert offload requires native Expert FSDP, AdamWSwap and cpu_offload=false")
    offloaded = _select_kimi_offloaded_experts(model, count)
    turbo = FSDPTurbo(config=config, model=model)
    if any(not getattr(m, "_relax_expert_offload_applied", False) for m in offloaded):
        raise RuntimeError("Use a Relax NPU Turbo image with Kimi partial Expert FSDP offload support")
    if cp > 1:
        from fsdp_turbo.distributed.context_parallel.ulysses.kda import get_ulysses_kda_forward
        from fsdp_turbo.distributed.context_parallel.ulysses.utils import get_ulysses_context

        group, _, size = get_ulysses_context()
        if size != cp or text.linear_attn_config["num_heads"] % cp:
            raise ValueError("Kimi CP group size must match the configuration and divide the KDA heads")
        for layer in turbo.model.language_model.model.layers:
            attn = layer.self_attn
            if layer.is_linear_attn:
                attn.forward = types.MethodType(get_ulysses_kda_forward(type(attn).forward, group), attn)
            else:
                if not hasattr(attn, "ulysses_group"):
                    raise RuntimeError("Use a Relax NPU Turbo image with Kimi CP support before enabling Ulysses")
                attn.ulysses_group = group
    device = make_current_torch_device()
    if not offloaded:
        turbo.model.to_empty(device="cpu" if parallel.fsdp_plan.cpu_offload else device)
    else:
        # Allocate CPU shards first so they never transiently occupy accelerator memory.
        for experts in offloaded:
            experts.to_empty(device="cpu")
        turbo.model._apply(lambda tensor: torch.empty_like(tensor, device=device) if tensor.is_meta else tensor)
        shards = [param.to_local() for module in offloaded for param in module.parameters()]
        if not shards or not all(shard.is_cpu for shard in shards):
            raise RuntimeError("Kimi expert placement does not match the selected CPU offload policy")
        size = sum(shard.numel() * shard.element_size() for shard in shards)
        logger.info(f"Kimi expert offload: {count} layers, {size / 2**30:.2f} GiB parameters per rank")
    # to_empty discards this non-persistent vision buffer. It is not in the HF index.
    pos = turbo.model.vision_tower.patch_embed.pos_emb
    pos.time_weight = (
        torch.from_numpy(get_1d_sincos_pos_embed(pos.dim, pos.num_frames)).float().unsqueeze(1).to(device)
    )
    if config.relax_performance.kimi_pairwise_fsdp:
        from relax.backends.fsdp_turbo.performance_ops.pairwise_fsdp import configure_pairwise_fsdp

        configure_pairwise_fsdp(turbo, parallel.fully_shard_parallel_size, device.type)
    load_kimi_k31_weights_sharded(turbo.model, args.hf_checkpoint)
    turbo.model._relax_kimi_sft = True
    set_sft_model_options(turbo.model, _kimi_sft_options(config.optimizer.optimizer_type))
    return turbo


def build_turbo_model(args: Namespace, turbo_config, hf_config, *, tokenizer: Any = None) -> torch.nn.Module:
    """Build the configured model and wrap it with FSDPTurbo."""
    is_deepseek_v41 = _is_deepseek_v41(hf_config)
    validate_turbo_config(
        turbo_config,
        single_replica_only=not is_sft_mode(args),
        native_cp=uses_native_cp(hf_config),
        native_kv_cp=is_deepseek_v41,
    )
    if is_deepseek_v41:
        validate_sft_kv_cp(
            turbo_config.distributed.kv_allgather_parallel_size,
            args.context_parallel_size,
            evaluation=args.eval_interval is not None and (args.eval_size is not None or bool(args.eval_prompt_data)),
        )

    # MoonEP's NPU backend still uses this legacy accelerator API.
    if not hasattr(torch.accelerator, "current_device"):
        torch.accelerator.current_device = torch.accelerator.current_device_index
    from fsdp_turbo.fsdp_turbo import FSDPTurbo

    # Preserve a torch.dtype from the YAML loader; string-mapping it would incorrectly hit the bf16 fallback.
    raw_dtype = turbo_config.model.torch_dtype
    if isinstance(raw_dtype, torch.dtype):
        torch_dtype = raw_dtype
    else:
        dtype_map = {
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
            "fp16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(str(raw_dtype).lower(), torch.bfloat16)
    logger.info(f"[fsdp_turbo] model.torch_dtype={raw_dtype!r} -> master dtype {torch_dtype}")
    if is_deepseek_v41:
        from .checkpoint import capture_engram_checkpoint
        from .deepseek_v41 import PAD_MULTIPLE, build_model, forward_nll, load_weights

        model = build_model(args.hf_checkpoint, tokenizer, turbo_config, torch_dtype)
        _apply_param_freeze(model, args)
        turbo = FSDPTurbo(config=turbo_config, model=model)
        with capture_engram_checkpoint(args, turbo.model) as digests:
            load_weights(turbo.model, args.hf_checkpoint, engram_digests=digests)
        # Count supervised targets on CPU. The native forward transfers only the current microbatch.
        set_sft_model_options(
            turbo.model,
            SFTModelOptions(native_nll=forward_nll, pad_multiple=PAD_MULTIPLE, post_process=not is_sft_mode(args)),
        )
    elif _is_kimi_k31(hf_config):
        turbo = _build_kimi_k31_turbo(args, turbo_config, torch_dtype)
    elif is_glm5_next(hf_config):
        turbo = build_glm5_next_turbo(args, turbo_config, torch_dtype)
    elif _is_qwen4_exp(hf_config):
        turbo = _build_qwen4_exp_turbo(args, turbo_config, torch_dtype)
    elif _is_deepseek_v4(hf_config):
        # 5L/256E ≈ 67 GiB BF16 — larger than one 61 GiB NPU — so the full
        # model cannot be moved to the accelerator before FSDP sharding.
        # Keep it on CPU through the FSDP wrap; only the local shards
        # (≈4.2 GiB/rank) are moved to the NPU right after the wrap.
        model = load_deepseek_v4_model(args.hf_checkpoint, torch_dtype, move_to_device=False)
        _apply_param_freeze(model, args)
        turbo = FSDPTurbo(config=turbo_config, model=model)
        # Meta-deferred random-init build (5L/256E): the skeleton was built
        # on meta device and FSDP/EP-wrapped without materializing, so here
        # only the local shards (a few GiB/rank) are allocated and filled
        # with the stock official init rules — no full-model host build.
        if getattr(model, "_built_on_meta", False):
            from fsdp_turbo.models.deepseek.deepseek_v4 import (
                materialize_deepseek_v4_model,
            )

            turbo.model.to_empty(device="cpu")
            materialize_deepseek_v4_model(turbo.model)
            if getattr(model, "_weights_path", None):
                # real weights: fill the local shards directly (no full
                # 67 GiB CPU build + whole-model pad_load). Per-rank IO is
                # the local expert block + a few GiB of shared params.
                load_deepseek_v4_weights_sharded(
                    turbo.model,
                    model._weights_path,
                    model_config=getattr(model, "_weights_config", None),
                )
        turbo.model.to(torch.device("cuda" if torch.cuda.is_available() else "npu"))
    else:
        model = load_hf_model(args.hf_checkpoint, torch_dtype)
        _apply_param_freeze(model, args)
        turbo = FSDPTurbo(config=turbo_config, model=model)

    return turbo
