# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Memory-bounded document packs with the same per-document CP shards as
MBS1."""

from dataclasses import dataclass
from itertools import accumulate

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class DocumentLayout:
    lengths: tuple[int, ...]
    cp_size: int = 1
    cp_rank: int = 0
    compress_ratio: int = 4

    def __post_init__(self):
        if not self.lengths or any(length <= 0 for length in self.lengths):
            raise ValueError("Packing requires positive document lengths")
        if self.cp_size < 1 or not 0 <= self.cp_rank < self.cp_size or self.compress_ratio < 1:
            raise ValueError("Invalid document CP geometry")

    @property
    def offsets(self):
        return (0, *accumulate(self.lengths))

    @property
    def padded_lengths(self):
        multiple = self.cp_size * self.compress_ratio
        return tuple(
            (length + multiple - 1) // multiple * multiple if self.cp_size > 1 else length for length in self.lengths
        )

    @property
    def local_lengths(self):
        return tuple(length // self.cp_size for length in self.padded_lengths)

    @property
    def local_offsets(self):
        return (0, *accumulate(self.local_lengths))

    def documents(self, tensor, dim=1, *, local=False):
        return tensor.split(self.local_lengths if local else self.lengths, dim=dim)

    def shard(self, tensor, dim=1, fill=0):
        """Slice metadata/targets; differentiable embeddings use the Turbo CP
        adapter."""
        result = []
        dim %= tensor.ndim
        for doc, padded, local in zip(self.documents(tensor, dim), self.padded_lengths, self.local_lengths):
            padding = [0] * (2 * (tensor.ndim - dim))
            padding[-1] = padded - doc.size(dim)
            doc = F.pad(doc, tuple(padding), value=fill)
            result.append(doc.narrow(dim, self.cp_rank * local, local))
        return torch.cat(result, dim=dim)

    def shift(self, tensor, fill=0, amount=1):
        """Shift within documents, never into the next document."""
        docs = []
        for doc in self.documents(tensor):
            count = min(amount, doc.size(1))
            docs.append(F.pad(doc[:, count:], (0, count), value=fill))
        return torch.cat(docs, dim=1)


def document_packs(lengths, limit, cp_size=1, compress_ratio=4):
    """Pair at most two documents; CP pairs stay within the standalone token
    peak."""
    if limit <= 0:
        raise ValueError("Packing requires a positive token budget")
    if cp_size > 1 and lengths:
        multiple = cp_size * compress_ratio
        largest_single = max((int(length) + multiple - 1) // multiple * multiple for length in lengths)
        limit = min(limit, largest_single)
        sizes = DocumentLayout(tuple(int(length) for length in lengths), cp_size, 0, compress_ratio).padded_lengths
        for index, (length, size) in enumerate(zip(lengths, sizes)):
            if not 0 < int(length) <= limit:
                raise ValueError(f"Document {index} length {length} exceeds token budget {limit}")
            if size > limit:
                raise ValueError(f"Document {index} needs {size} physical tokens after CP padding, budget is {limit}")
        # Adjacency can strand two short documents on opposite sides of a long
        # one. Pair the shortest available documents within this same rank and
        # optimizer step. No live-graph overlap or cross-rank data movement.
        remaining = sorted(range(len(lengths)), key=lambda index: (sizes[index], index))
        packs = []
        cursor = 0
        while cursor + 1 < len(remaining):
            first, second = remaining[cursor : cursor + 2]
            if sizes[first] + sizes[second] > limit:
                break
            packs.append(sorted((first, second)))
            cursor += 2
        packs.extend([index] for index in remaining[cursor:])
        return sorted(packs, key=lambda pack: pack[0])
    packs, current, used = [], [], 0
    for index, length in enumerate(lengths):
        length = int(length)
        if not 0 < length <= limit:
            raise ValueError(f"Document {index} length {length} exceeds token budget {limit}")
        size = DocumentLayout((length,), cp_size, 0, compress_ratio).padded_lengths[0]
        if size > limit:
            raise ValueError(f"Document {index} needs {size} physical tokens after CP padding, budget is {limit}")
        if current and (used + size > limit or len(current) == 2):
            packs.append(current)
            current, used = [], 0
        current.append(index)
        used += size
    if current:
        packs.append(current)
    return packs


def document_weighted_mean(nll, targets, weights, layout, cp_group=None):
    """Match the baseline's per-document MTP mean times main-token weight."""
    sums = torch.stack([doc.sum() for doc in layout.documents(nll, local=True)])
    counts = torch.stack([doc.ne(-100).sum() for doc in layout.documents(targets, local=True)])
    if layout.cp_size > 1:
        import torch.distributed as dist
        from fsdp_turbo.distributed.context_parallel.loss import cp_all_reduce_forward_backward

        sums = cp_all_reduce_forward_backward(sums, cp_group)
        dist.all_reduce(counts, group=cp_group)
    means = sums / counts.clamp_min(1)
    return (means * weights).sum() / weights.sum().clamp_min(1)


def packed_sft_loss(model, data, indices, device, mtp_scaling, per_token_loss, step_count):
    from .model_utils import (
        _collate_multimodal_inputs,
        _ensure_mm_token_type_ids,
        _forward_token_nll,
        _supervised_mask,
        _take_mtp_loss,
        _ulysses_cp_context,
    )

    if not per_token_loss or not step_count or not model.model.sft_chunk_rows:
        raise ValueError("Document packing requires chunk loss and whole-step token normalization")
    group, rank, size = _ulysses_cp_context()
    layout = DocumentLayout(
        tuple(int(data["total_lengths"][i]) for i in indices),
        size,
        rank,
        int(model.model.config.text_config.indexer_compress_ratio),
    )
    ids = torch.cat([data["tokens"][i][:length].reshape(1, -1) for i, length in zip(indices, layout.lengths)], 1)
    ids = ids.to(device=device, dtype=torch.long)
    targets = torch.full_like(ids, -100)
    mask = torch.zeros_like(ids, dtype=torch.float32)
    mtp_mask = torch.zeros_like(ids, dtype=torch.bool)
    positions = []
    multimodal = data.get("multimodal_train_inputs")
    for i, start, length in zip(indices, layout.offsets, layout.lengths):
        supervised = _supervised_mask(data["loss_masks"][i], length, device)
        mask[:, start : start + length - 1] = supervised
        targets[:, start : start + length - 1] = ids[:, start + 1 : start + length].masked_fill(supervised == 0, -100)
        mtp_mask[:, start : start + length - 1] = data["loss_masks"][i][1:length].to(device, dtype=torch.bool)
        grid = (
            {}
            if multimodal is None
            else {
                k: torch.as_tensor(v).cpu()
                for k, v in (multimodal[i] or {}).items()
                if k in ("image_grid_thw", "video_grid_thw")
            }
        )
        if grid:
            doc = data["tokens"][i][:length].reshape(1, -1).cpu()
            _ensure_mm_token_type_ids(model, doc, grid)
            pos, _ = model.model.model.get_rope_index(input_ids=doc, **grid)
        else:
            pos = torch.arange(length).view(1, 1, -1).expand(3, 1, -1)
        positions.append(pos)
    weights = torch.stack([doc.sum() for doc in layout.documents(mask)])
    mm = _collate_multimodal_inputs(multimodal, indices, device)
    nll = _forward_token_nll(
        model,
        ids,
        torch.ones_like(ids),
        sft_targets=targets,
        labels=ids if mtp_scaling else None,
        mtp_loss_mask=mtp_mask if mtp_scaling else None,
        sft_packing_layout=layout,
        sft_doc_weights=weights,
        sft_backbone_positions=torch.cat(positions, -1).to(device),
        **mm,
    )
    local_mask = layout.shard(mask)
    nll_sum = (nll * local_mask).sum()
    if size > 1:
        from fsdp_turbo.distributed.context_parallel.loss import cp_all_reduce_forward_backward

        nll_sum = cp_all_reduce_forward_backward(nll_sum, group)
    count = weights.sum()
    loss = nll_sum / step_count
    metrics = {
        "loss": (nll_sum / count.clamp_min(1)).detach().item(),
        "nll_sum": nll_sum.detach().item(),
        "token_count": count.item(),
    }
    if mtp_scaling:
        mtp = _take_mtp_loss(model)
        if mtp is None:
            raise RuntimeError("Packing did not return enabled MTP loss")
        loss = loss + mtp_scaling * mtp * count / step_count
        metrics.update(
            mtp_loss=mtp.detach().item(), mtp_numerator=(mtp * count).detach().item(), mtp_denominator=count.item()
        )
    return loss, metrics
