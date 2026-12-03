# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""On-wire schema for delta sync: per-parameter manifest, flush container,
checksum.

Positions use absolute int32 indices or an opt-in word bitmap, followed by
parameter-dtype values. Values are sent verbatim in the parameter's dtype.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class DeltaParam:
    """Per-parameter manifest entry for a single chunk / bucket.

    Offsets are byte offsets into the surrounding ``__positions__`` blob and
    element offsets into the surrounding ``__values__`` tensor.
    """

    name: str
    dtype: str
    shape: list[int]
    pos_start: int
    pos_end: int
    pos_width: int  # 4 for absolute int32; 0 for a word32 bitmap
    val_start: int
    val_end: int


def hash_with_flags(tensor: torch.Tensor, flags: torch.Tensor) -> tuple[int, list[int]]:
    """Read one hash and its device-side admission predicates in one fence."""
    if flags.device != tensor.device:
        raise ValueError("Hash predicates must share their payload device")
    digest = torch.hash_tensor(tensor).reshape(1).view(torch.int64)
    packed = torch.cat((digest, flags.to(dtype=torch.int64).reshape(-1)))
    result = packed.cpu().tolist()
    return int(result[0]) & ((1 << 64) - 1), result[1:]


def checksum(
    positions: torch.Tensor,
    values: torch.Tensor,
    *,
    value_hash: int | None = None,
    checks: torch.Tensor | None = None,
) -> int:
    """Wire-corruption check; sender computes pre-flush, receiver post-recv.

    Uses ``torch.hash_tensor`` (XOR-reduce over uint64 bitcast); one reduction
    plus one ``.item()`` sync per argument.
    """
    if checks is None:
        p = int(torch.hash_tensor(positions).item()) if positions.numel() else 0
    else:
        p, valid = hash_with_flags(positions, checks)
        if not all(valid):
            raise ValueError("Invalid bitmap position count or tail bits")
    # PyTorch exposes the float8 storage but has no xor reduction for it.
    # Hash the encoded byte, including E8M0, without a numerical conversion.
    if values.element_size() == 1 and values.is_floating_point():
        values = values.view(torch.uint8)
    if value_hash is None:
        value_hash = int(torch.hash_tensor(values).item()) if values.numel() else 0
    v = value_hash
    return p ^ (v << 1)
