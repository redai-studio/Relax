# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Lossless ordered uint16 IDs in int32 publication words; 65535 encodes -1."""

import torch


def encode(indices: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    if indices.dtype != torch.int32 or indices.ndim != 2 or indices.shape[1] != 2048:
        raise ValueError("Ordered uint16 replay requires int32 [rows, 2048] IDs")
    if out is not None and (
        out.dtype != torch.int32 or out.device != indices.device or out.shape != (indices.shape[0], 1024)
    ):
        raise ValueError("Ordered uint16 output must be int32 [rows, 1024] on the input device")
    if indices.is_cuda:
        from ._ordered_cuda import encode as encode_cuda

        return encode_cuda(indices, out=out)
    # The model adapter must enforce context<=65535 before graph capture.
    values = indices & 65535
    packed = (values[:, 0::2] | (values[:, 1::2] << 16)).contiguous()
    return packed if out is None else out.copy_(packed)


def decode(words: torch.Tensor) -> torch.Tensor:
    if words.dtype != torch.int32 or words.ndim != 2 or words.shape[1] != 1024:
        raise ValueError("Ordered uint16 replay requires int32 [rows, 1024] words")
    values = torch.stack((words & 65535, (words >> 16) & 65535), dim=-1).flatten(1)
    return values.masked_fill(values == 65535, -1)
