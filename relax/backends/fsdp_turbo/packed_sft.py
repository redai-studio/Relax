# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Memory-bounded document packs with the same per-document CP shards as
MBS1."""

from dataclasses import dataclass
from itertools import accumulate

import torch
import torch.nn.functional as F

from relax.utils.data.document_packing import padded_length


def indexer_compress_ratio(text_config) -> int:
    if isinstance(text_config, dict):
        for key in ("indexer_compress_ratio", "index_kpool"):
            if text_config.get(key) is not None:
                return int(text_config[key])
        raise KeyError("text_config missing indexer_compress_ratio / index_kpool")
    for attr in ("indexer_compress_ratio", "index_kpool"):
        val = getattr(text_config, attr, None)
        if val is not None:
            return int(val)
    raise AttributeError("text_config missing indexer_compress_ratio / index_kpool")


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
        return tuple(padded_length(length, self.cp_size, self.compress_ratio) for length in self.lengths)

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


def _document_positions(model, data, index: int, length: int) -> torch.Tensor:
    """Construct the positions of one document before packing."""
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


def packed_sft_nll_stats(model, data, indices, device, *, with_mtp: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Return CP-reduced NLL and the full pack token count for training or
    evaluation."""
    from .model_utils import (
        _collate_multimodal_inputs,
        _forward_token_nll,
        _supervised_mask,
        _ulysses_cp_context,
    )
    from .models.glm5_next import glm5_next_token_nll
    from .sft_options import get_sft_model_options

    inner = getattr(model, "model", model)
    sft_options = get_sft_model_options(inner)
    group, rank, size = _ulysses_cp_context()
    layout = DocumentLayout(
        tuple(int(data["total_lengths"][i]) for i in indices),
        size,
        rank,
        indexer_compress_ratio(inner.config.text_config),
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
        if not sft_options.use_supervised_projection:
            positions.append(_document_positions(model, data, i, length))
    weights = torch.stack([doc.sum() for doc in layout.documents(mask)])
    mm = _collate_multimodal_inputs(
        multimodal,
        indices,
        device,
        preserve_vision_metadata=getattr(inner, "_relax_vision_metadata", False),
    )
    if sft_options.use_supervised_projection:
        nll = glm5_next_token_nll(model, ids, torch.ones_like(ids), targets, mm, device, packed_layout=layout)
    else:
        nll = _forward_token_nll(
            model,
            ids,
            torch.ones_like(ids),
            sft_targets=targets,
            labels=ids if with_mtp else None,
            mtp_loss_mask=mtp_mask if with_mtp else None,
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
    return nll_sum, weights.sum()


def packed_sft_loss(model, data, indices, device, mtp_scaling, per_token_loss, step_count):
    from .model_utils import _take_mtp_loss
    from .sft_options import get_sft_model_options

    inner = getattr(model, "model", model)
    has_chunked_head = (
        bool(getattr(inner, "sft_chunk_rows", 0)) or get_sft_model_options(inner).use_supervised_projection
    )
    if not per_token_loss or not step_count or not has_chunked_head:
        raise ValueError("Document packing requires chunk loss and whole-step token normalization")
    nll_sum, count = packed_sft_nll_stats(model, data, indices, device, with_mtp=bool(mtp_scaling))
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
