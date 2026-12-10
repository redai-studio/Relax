# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Document packing for fsdp_turbo RL forwards.

Packs response-labelled RL samples into the same memory-bounded document packs
the SFT path uses and slices per-sample response log-probs at document-local
next-token frames. The model patches in ``packed_model.py`` and the layout in
``packed_sft.py`` are shared, so packed RL forwards keep per-document attention
isolation without cross-document supervision.
"""

from typing import Any

import torch

from .packed_sft import DocumentLayout


def _document_positions(model, data, index: int, length: int) -> torch.Tensor:
    """M-RoPE positions for one document, mirroring the packed SFT call."""
    from .model_utils import _ensure_mm_token_type_ids

    multimodal = data.get("multimodal_train_inputs")
    grid = (
        {}
        if multimodal is None
        else {
            key: torch.as_tensor(value).cpu()
            for key, value in (multimodal[index] or {}).items()
            if key in ("image_grid_thw", "video_grid_thw")
        }
    )
    if grid:
        doc = data["tokens"][index][:length].reshape(1, -1).cpu()
        _ensure_mm_token_type_ids(model, doc, grid)
        position_ids, _ = model.model.model.get_rope_index(input_ids=doc, **grid)
        return position_ids
    return torch.arange(length).view(1, 1, -1).expand(3, 1, -1)


def packed_response_log_probs(
    model: torch.nn.Module,
    data: dict,
    indices,
    device: torch.device,
    *,
    temperature: float = 1.0,
    with_mtp: bool = False,
    with_entropy: bool = False,
    routing_replay: Any | None = None,
    rollout_id: int | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None]:
    """Per-sample response log-probs for one packed RL microbatch.

    Concatenates the selected samples into a single padded-free document
    row, forwards once, and slices each sample's response log-probs at the
    same ``[prompt_len - 1, total_len - 1)`` frame the unpacked path uses
    (``_slice_response_log_probs``). ``with_mtp`` labels the pack so the
    patched forward stashes the MTP loss supervised on response tokens.

    With Ulysses CP the forward returns the local shard of the packed row;
    each sample's response frame is intersected with this rank's window,
    fragments are gathered across the CP group (differentiably, mirroring the
    SFT statistics' CP reductions) and the complete per-sample log-probs are
    returned, so callers stay CP-unaware.

    ``with_entropy`` (``--use-rollout-entropy``) additionally returns
    per-sample response token entropy (nats) sliced with the identical
    frames; the second element is ``None`` otherwise.
    """
    from .model_utils import (
        _collate_multimodal_inputs,
        _forward_token_nll,
        _gather_fragments,
        _ulysses_cp_context,
    )

    inner = getattr(model, "model", model)
    if not getattr(inner, "sft_chunk_rows", 0):
        raise ValueError("RL document packing requires chunk loss (memory.chunk_loss)")
    group, rank, size = _ulysses_cp_context()
    lengths = tuple(int(data["total_lengths"][i]) for i in indices)
    layout = DocumentLayout(lengths, size, rank, int(inner.config.text_config.indexer_compress_ratio))
    ids = torch.cat(
        [data["tokens"][i][:length].reshape(1, -1) for i, length in zip(indices, layout.lengths)], dim=1
    ).to(device=device, dtype=torch.long)
    if routing_replay is not None:
        # Rows follow the same document order as ``ids``; the controller raises
        # for CP>1 until CP sharding is implemented.
        routing_replay.begin_packed(
            data,
            indices,
            layout.lengths,
            device,
            rollout_id=rollout_id,
            cp_size=size,
        )
    targets = torch.full_like(ids, -100)
    mtp_mask = torch.zeros_like(ids, dtype=torch.bool)
    has_mtp = False
    positions = []
    for index, start, length in zip(indices, layout.offsets, layout.lengths):
        targets[:, start : start + length - 1] = ids[:, start + 1 : start + length]
        response_length = int(data["response_lengths"][index])
        response_mask = data["loss_masks"][index]
        if response_mask.numel() != response_length:
            raise ValueError(
                f"loss_masks[{index}] has {response_mask.numel()} entries but the response has {response_length} tokens"
            )
        prompt_length = length - response_length
        if with_mtp and prompt_length >= 1 and response_length >= 1:
            mtp_mask[:, start + prompt_length - 1 : start + length - 1] = response_mask.to(
                device=device, dtype=torch.bool
            )
            has_mtp = True
        positions.append(_document_positions(model, data, index, length))
    mm = _collate_multimodal_inputs(data.get("multimodal_train_inputs"), indices, device)
    entropy_stash = {} if with_entropy else None
    nll = _forward_token_nll(
        model,
        ids,
        torch.ones_like(ids),
        temperature=temperature,
        sft_targets=targets,
        labels=ids if with_mtp and has_mtp else None,
        mtp_loss_mask=mtp_mask if with_mtp and has_mtp else None,
        entropy_stash=entropy_stash,
        sft_packing_layout=layout,
        sft_doc_weights=torch.stack([doc.sum() for doc in layout.documents(mtp_mask.to(torch.float32))]),
        sft_backbone_positions=torch.cat(positions, -1).to(device),
        **mm,
    )
    row = nll[0]
    if torch.is_grad_enabled() and not nll.requires_grad:
        raise RuntimeError(
            "Packed RL forward returned an NLL shard without an autograd graph. "
            "The fsdp_turbo fused-CE head must keep the shard attached; SFT with "
            "ulysses_parallel_size>1 backprops through the same forward, so compare "
            "the two call paths if this triggers during the GRPO training pass."
        )
    entropy_row = None
    if entropy_stash is not None:
        position_entropy = entropy_stash.get("entropy")
        if position_entropy is None:
            raise RuntimeError(
                "use_rollout_entropy requested but the packed forward produced no token entropy "
                f"({entropy_stash.get('entropy_error') or 'no capture'}). Install the LM-head capture "
                "via install_entropy_head_capture, or check the head forward logs."
            )
        entropy_row = position_entropy[0].detach()
    if size == 1:
        response_log_probs = []
        response_entropies = [] if entropy_row is not None else None
        for index, start, length in zip(indices, layout.offsets, layout.lengths):
            response_length = int(data["response_lengths"][index])
            prompt_length = length - response_length
            if prompt_length < 1 or response_length < 1:
                response_log_probs.append(torch.empty(0, dtype=nll.dtype, device=nll.device))
                if response_entropies is not None:
                    response_entropies.append(torch.empty(0, dtype=torch.float32, device=nll.device))
            else:
                response_log_probs.append(-row[start + prompt_length - 1 : start + length - 1])
                if response_entropies is not None:
                    response_entropies.append(entropy_row[start + prompt_length - 1 : start + length - 1])
        return response_log_probs, response_entropies

    # Ulysses CP: rank ``r`` holds document-local positions
    # [r * local_i, (r + 1) * local_i) of each padded document, stacked at
    # ``layout.local_offsets``. Intersect the response frame with that window,
    # then gather fragments across the group. Every rank can compute every
    # other rank's fragment sizes from the shared layout, so only the tensors
    # themselves travel.
    frames = []
    for index, length in zip(indices, layout.lengths):
        response_length = int(data["response_lengths"][index])
        prompt_length = length - response_length
        frames.append((prompt_length - 1, length - 1) if prompt_length >= 1 and response_length >= 1 else None)
    sizes_per_rank = []
    for shard_rank in range(size):
        sizes_per_rank.append(
            [
                0
                if frame is None
                else max(0, min(frame[1], (shard_rank + 1) * local) - max(frame[0], shard_rank * local))
                for frame, local in zip(frames, layout.local_lengths)
            ]
        )
    fragments = []
    entropy_fragments = [] if entropy_row is not None else None
    for frame, local_start, local_length in zip(frames, layout.local_offsets, layout.local_lengths):
        low, high = rank * local_length, (rank + 1) * local_length
        if frame is None or min(frame[1], high) <= max(frame[0], low):
            fragments.append(torch.empty(0, dtype=nll.dtype, device=nll.device))
            if entropy_fragments is not None:
                entropy_fragments.append(torch.empty(0, dtype=torch.float32, device=nll.device))
            continue
        begin = local_start + max(frame[0], low) - low
        end = local_start + min(frame[1], high) - low
        fragments.append(-row[begin:end])
        if entropy_fragments is not None:
            entropy_fragments.append(entropy_row[begin:end])
    local_flat = torch.cat(fragments)
    if torch.is_grad_enabled() and not local_flat.requires_grad:
        # This rank's document shard misses every response frame, so the
        # concatenation holds only detached empty slices; anchor it to the
        # (attached) NLL shard so the collective autograd stays connected.
        local_flat = local_flat + nll.sum() * 0.0
    gathered = _gather_fragments(local_flat, sizes_per_rank, group)
    response_log_probs = [
        torch.cat([gathered[shard].split(sizes_per_rank[shard])[doc] for shard in range(size)])
        for doc in range(len(indices))
    ]
    if entropy_fragments is None:
        return response_log_probs, None
    with torch.no_grad():
        gathered_entropy = _gather_fragments(torch.cat(entropy_fragments), sizes_per_rank, group)
    response_entropies = [
        torch.cat([gathered_entropy[shard].split(sizes_per_rank[shard])[doc] for shard in range(size)])
        for doc in range(len(indices))
    ]
    return response_log_probs, response_entropies
