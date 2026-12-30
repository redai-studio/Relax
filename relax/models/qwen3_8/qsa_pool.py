# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Mean pooling for QSA keys in reconstructed document order."""

import torch
from torch import Tensor

from relax.backends.megatron.sm_metadata import use_sm_metadata


def _block_indices(valid: Tensor, *, use_sm: bool) -> tuple[Tensor, Tensor]:
    if not use_sm or not valid.numel():
        return valid.nonzero(as_tuple=True)

    from relax.backends.megatron.sm_metadata import selected_offsets

    # Read the count through the SM kernel, then recover the original row-major indices.
    offsets = selected_offsets(valid, "qsa_pool")
    return offsets // valid.size(1), offsets % valid.size(1)


def pool_complete_blocks(
    raw_keys: Tensor, doc_ids: Tensor, num_docs: int, max_doc_len: int, ratio: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Reduce each complete block once, without floating-point atomic adds.

    CP reconstruction has restored contiguous documents. Block boundaries
    restart at each document, including after a partial tail or empty row.
    """
    lengths = torch.zeros(num_docs, device=raw_keys.device, dtype=torch.long)
    lengths.scatter_add_(0, doc_ids.long(), torch.ones_like(doc_ids, dtype=torch.long))
    columns = torch.arange(max_doc_len // ratio, device=raw_keys.device)
    valid = columns.unsqueeze(0) < (lengths // ratio).unsqueeze(1)
    use_sm = valid.is_cuda and use_sm_metadata.get()
    doc, block = _block_indices(valid, use_sm=use_sm)
    starts = lengths.cumsum(0) - lengths
    first = starts[doc] + block * ratio
    rows = first[:, None] + torch.arange(ratio, device=raw_keys.device)
    width = raw_keys.size(-1)
    keys = raw_keys.index_select(0, rows.flatten()).reshape(-1, ratio, width).float()
    if ratio == 4:
        # Changing the FP32 reduction order can flip top-k near a tie.
        a, b, c, d = keys.unbind(1)
        means = ((a + b) + (c + d)) * 0.25
    else:
        means = keys.mean(dim=1)
    pooled = raw_keys.new_zeros(num_docs, columns.numel(), width)
    pooled[doc, block] = means.to(raw_keys.dtype)
    return pooled, (columns * ratio).expand(num_docs, -1), valid
