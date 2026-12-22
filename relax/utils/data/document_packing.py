# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CPU-only document packing shared by the dispatcher and train actors."""


def padded_length(length: int, cp_size: int = 1, compress_ratio: int = 4) -> int:
    if length <= 0 or cp_size < 1 or compress_ratio < 1:
        raise ValueError("Invalid document packing geometry")
    multiple = cp_size * compress_ratio
    return (length + multiple - 1) // multiple * multiple if cp_size > 1 else length


def document_packs(lengths, limit, cp_size=1, compress_ratio=4):
    """Pair at most two documents; CP pairs stay within the standalone token
    peak."""
    if limit <= 0:
        raise ValueError("Packing requires a positive token budget")
    if cp_size > 1 and lengths:
        multiple = cp_size * compress_ratio
        largest_single = max((int(length) + multiple - 1) // multiple * multiple for length in lengths)
        limit = min(limit, largest_single)
        sizes = [padded_length(int(length), cp_size, compress_ratio) for length in lengths]
        for index, (length, size) in enumerate(zip(lengths, sizes)):
            if not 0 < int(length) <= limit:
                raise ValueError(f"Document {index} length {length} exceeds token budget {limit}")
            if size > limit:
                raise ValueError(f"Document {index} needs {size} physical tokens after CP padding, budget is {limit}")
        # Adjacency can strand two short documents on opposite sides of a long
        # one. Pair the shortest available documents in the supplied optimizer
        # batch selection. The caller owns rank placement; this is metadata only.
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
        size = padded_length(length, cp_size, compress_ratio)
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
