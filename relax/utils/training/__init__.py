# Copyright (c) 2026 Relax Authors. All Rights Reserved.


def projection_chunk_size(rows: int) -> int:
    """Chunked LM heads need a positive row budget even when PPL chunking is disabled."""
    return rows if rows > 0 else 1024
