# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Bounded position representation; values keep their native storage words."""

import math

import torch


# Small slots cost more to sort/expand than the Socket bytes they save.
MIN_POSITION_SAVINGS = 4 << 20


def bitmap_bytes(volume: int) -> int:
    return 4 * ((volume + 31) // 32)


def candidate(entry: dict) -> bool:
    if entry["full"]:
        return False
    packed = bitmap_bytes(math.prod(entry["shape"]))
    original = 4 * entry["count"]
    return packed > 0 and 2 * packed <= original and original - packed >= MIN_POSITION_SAVINGS


def source_workspace_bytes(entries: list[dict]) -> int:
    """Reserve packed/raw copies and conservative sort/permutation scratch."""
    packed = sum(
        (4 * e["count"] if not e["full"] else 0) + e["count"] * getattr(torch, e["dtype"]).itemsize for e in entries
    )
    sorting = max(
        (e["count"] * (64 + 4 * getattr(torch, e["dtype"]).itemsize) for e in entries if candidate(e)), default=0
    )
    return 2 * packed + sorting + sum(bitmap_bytes(math.prod(e["shape"])) for e in entries if candidate(e))


def decode_workspace_bytes(entries: list[dict]) -> int:
    return max(
        (
            8 * ((math.prod(e["shape"]) + 31) // 32) + 12 * e["count"]
            for e in entries
            if not e["full"] and e.get("pos_width", 4) == 0
        ),
        default=0,
    )


def prepare(entries: list[dict], positions: torch.Tensor, values: torch.Tensor) -> tuple[list[int], torch.Tensor]:
    """Mutate only the encoder's independent, contiguous cat buffers.

    A failed uniqueness/range predicate keeps both positions and values in
    their original order. No GPU predicate is read by this function.
    """
    eligible, flags = [], []
    for i, entry in enumerate(entries):
        if not candidate(entry):
            continue
        indices = positions[entry["pos_start"] : entry["pos_end"]].view(torch.int32)
        ordered, permutation = indices.sort(stable=True)
        valid = ((ordered >= 0) & (ordered < math.prod(entry["shape"]))).all()
        if ordered.numel() > 1:
            valid = valid & (ordered[1:] > ordered[:-1]).all()
        words = (
            values[entry["val_start"] : entry["val_end"]].view(torch.uint8).view(entry["count"], values.element_size())
        )
        words.copy_(torch.where(valid, words[permutation], words))
        indices.copy_(torch.where(valid, ordered, indices))
        eligible.append(i)
        flags.append(valid)
    return eligible, torch.stack(flags)


def pack(indices: torch.Tensor, volume: int) -> torch.Tensor:
    if indices.is_cuda:
        import triton

        from .bitmap_kernels import mark

        words = torch.zeros((volume + 31) // 32, dtype=torch.int32, device=indices.device)
        mark[(triton.cdiv(indices.numel(), 256),)](indices, words, indices.numel(), BLOCK=256)
        return words.view(torch.uint8)
    bits = torch.zeros(bitmap_bytes(volume) * 8, dtype=torch.uint8, device=indices.device)
    bits[indices.long()] = 1
    return (bits.view(-1, 8).to(torch.int16) * (1 << torch.arange(8))).sum(1).to(torch.uint8)


def compact(entries: list[dict], positions: torch.Tensor, eligible: list[int], flags: list[int]) -> torch.Tensor:
    if not any(flags):
        return positions
    accepted = {i for i, flag in zip(eligible, flags, strict=True) if flag}
    parts, offset = [], 0
    for i, entry in enumerate(entries):
        block = positions[entry["pos_start"] : entry["pos_end"]]
        if i in accepted:
            block = pack(block.view(torch.int32), math.prod(entry["shape"]))
            entry["pos_width"] = 0
        entry["pos_start"], entry["pos_end"] = offset, offset + block.numel()
        parts.append(block)
        offset += block.numel()
    return torch.cat(parts)


def _counts(blob: torch.Tensor) -> torch.Tensor:
    import triton

    from .bitmap_kernels import counts_kernel

    words = blob.view(torch.int32)
    counts = torch.empty_like(words)
    counts_kernel[(triton.cdiv(words.numel(), 256),)](words, counts, words.numel(), BLOCK=256)
    return counts


def checks(params: list[dict], positions: torch.Tensor) -> torch.Tensor:
    flags = []
    for entry in params:
        if entry["pos_width"] != 0:
            continue
        volume = math.prod(entry["shape"])
        blob = positions[entry["pos_start"] : entry["pos_end"]]
        if blob.is_cuda:
            valid = _counts(blob).sum(dtype=torch.int64) == entry["count"]
            if tail := volume % 32:
                invalid = ~((1 << tail) - 1) & 0xFFFFFFFF
                if invalid >= 1 << 31:
                    invalid -= 1 << 32
                valid = valid & ((blob.view(torch.int32)[-1] & invalid) == 0)
        else:
            bits = ((blob[:, None] >> torch.arange(8, dtype=torch.uint8)) & 1).reshape(-1)
            valid = (bits[:volume].sum() == entry["count"]) & ~bits[volume:].any()
        flags.append(valid)
    return torch.stack(flags)


def unpack(blob: torch.Tensor, volume: int, count: int) -> torch.Tensor:
    """Restore positions after the caller has checked count and tail bits."""
    if blob.is_cuda:
        import triton

        from .bitmap_kernels import expand_kernel

        words = blob.view(torch.int32)
        counts = _counts(blob)
        prefix = counts.cumsum(0, dtype=torch.int32)
        output = torch.empty(count, dtype=torch.int32, device=blob.device)
        expand_kernel[(triton.cdiv(words.numel(), 64),)](words, prefix, output, words.numel(), volume, BLOCK=64)
        return output
    bits = ((blob[:, None] >> torch.arange(8, dtype=torch.uint8)) & 1).reshape(-1)
    return bits[:volume].nonzero().reshape(-1).to(torch.int32)
