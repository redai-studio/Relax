# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Whole-document context parallelism for packed HY4 training."""

import json
import os
from functools import lru_cache
from pathlib import Path

import torch

from .routing import _Exchange


def assign(lengths, size):
    if len(lengths) < size or not size or min(lengths) < 1:
        raise ValueError("A HY4 pack needs at least one complete document per context rank")
    bins = [[] for _ in range(size)]
    totals = [0] * size
    for j in sorted(range(len(lengths)), key=lambda j: -lengths[j]):
        k = min(range(size), key=totals.__getitem__)
        bins[k].append(j)
        totals[k] += lengths[j]
    return [sorted(indices) for indices in bins]


def zigzag(x, lengths, bins, cp):
    """Move only the collapsed final hidden states to Megatron's loss
    layout."""
    size, rank = cp.size(), cp.rank()
    local = [lengths[j] for j in bins[rank]]
    if sum(local) != x.shape[0] or any(n % (2 * size) for n in lengths):
        raise ValueError("Missing CP alignment")
    parts = [doc.reshape(2 * size, -1, x.shape[-1]) for doc in x.split(local)]
    # Pack the first and mirrored halves per destination, then exchange.
    block = torch.cat(parts, dim=1)
    send = torch.cat((block[:size], block[size:].flip(0)), dim=1).flatten(0, 1)
    recv = [sum(lengths[j] for j in group) // size for group in bins]
    result = _Exchange.apply(send, [recv[rank]] * size, recv, cp)
    chunks = [None] * len(lengths)
    for by_src, group in zip(result.split(recv), bins, strict=True):
        widths = [lengths[j] // (2 * size) for j in group]
        halves = by_src.reshape(2, -1, x.shape[-1]).split(widths, dim=1)
        for j, part in zip(group, halves, strict=True):
            chunks[j] = part.flatten(0, 1)
    return torch.cat(chunks)


@lru_cache(maxsize=1)
def _audit_dir(path: str) -> Path:
    # The launcher creates the directory on its host. Other hosts may
    # use node-local storage to avoid synchronous shared writes.
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    return root


def local_inputs(ids, params, layout, pixels, cp, first):
    cu = params.cu_seqlens_q_cpu
    valid = params.valid_seqlens_q_cpu
    lengths = tuple(b - a for a, b in zip(cu, cu[1:]))
    if not layout:
        layout = ((),) * len(valid)
    if len(valid) != len(layout) or len(lengths) != len(valid) or sum(lengths) != ids.numel() or ids.shape[0] != 1:
        raise ValueError(
            f"Incomplete global THD row {len(valid)=} {len(layout)=} {len(lengths)=} {sum(lengths)=} {ids.shape=}"
        )
    bins = assign(lengths, cp.size())
    docs = bins[cp.rank()]
    ids = torch.cat([ids[:, cu[j] : cu[j + 1]] for j in docs], dim=1)
    sizes = [sum(h * w for _, h, w in spans) for spans in layout]
    local_layout = tuple(layout[j] for j in docs)
    if first and any(sizes):
        buf = pixels.split(sizes)
        pixels = torch.cat([buf[j] for j in docs]) if any(local_layout) else None
    if not any(local_layout):
        local_layout = ()
    path = os.environ.get("HY4_PACK_AUDIT")
    if path:
        rec = dict(
            cp=cp.rank(),
            first=first,
            docs=docs,
            total=sum(valid),
            physical=sum(lengths),
            local_tokens=sum(valid[j] for j in docs),
            local_physical=ids.numel(),
            images=sum(map(len, local_layout)),
            visual=sum(h // 2 * (w // 2 + 1) for spans in local_layout for _, h, w in spans),
            lengths=[valid[j] for j in docs],
            patches=0 if pixels is None else pixels.shape[0],
        )
        with (_audit_dir(path) / f"{int(first)}-{cp.rank()}.jsonl").open("a") as out:
            print(json.dumps(rec), file=out)
    return ids, tuple(lengths[j] for j in docs), local_layout, pixels, (lengths, bins, cp)
