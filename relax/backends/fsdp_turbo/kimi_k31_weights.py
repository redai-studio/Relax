# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Materialize only the local FSDP/EP slices of a Kimi K3.1 Pro HF
checkpoint."""

import json
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch


def unpack_mxfp4(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """E2M1, low nibble first, with one E8M0 exponent per 32 consecutive
    weights."""
    if packed.dtype != torch.uint8 or scale.dtype != torch.uint8 or packed.ndim != 2:
        raise ValueError("Kimi MXFP4 expects uint8 packed weights and E8M0 scales")
    if packed.shape[1] % 16 or scale.shape != (packed.shape[0], packed.shape[1] // 16) or torch.any(scale == 255):
        raise ValueError("Invalid Kimi MXFP4 block count or reserved E8M0 scale")
    # Decode one projection at a time on the host.
    magnitudes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    values = torch.cat((magnitudes, -magnitudes))
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(-1, 32)
    decoded = torch.ldexp(values[codes.long()], scale.reshape(-1, 1).int() - 127)
    return decoded.reshape(packed.shape[0], -1).to(torch.bfloat16)


def _read_expert_columns(
    read: Any, key: str, shape: tuple[int, int], start: int, stop: int, *, packed: bool
) -> torch.Tensor:
    """Read the local input columns of a HF [out, in] projection."""
    rows, width = shape
    if not packed:
        source = read(key)
        if tuple(source.get_shape()) != shape:
            raise ValueError(f"Invalid expert shape for {key}: expected {shape}")
        return source[:, start:stop]

    data = read(key + "_packed")
    scales = read(key + "_scale")
    if width % 32 or tuple(data.get_shape()) != (rows, width // 2) or tuple(scales.get_shape()) != (rows, width // 32):
        raise ValueError(f"Invalid MXFP4 expert shape for {key}: expected decoded shape {shape}")
    # One E8M0 scale covers 16 packed bytes. Decode only blocks intersecting this rank.
    first, end = start // 32, (stop + 31) // 32
    decoded = unpack_mxfp4(data[:, first * 16 : end * 16], scales[:, first:end])
    return decoded[:, start - first * 32 : stop - first * 32]


def _copy_experts(
    name: str, local: torch.Tensor, offsets: tuple[int, ...], width: int, read: Any, index: dict[str, str]
) -> None:
    prefix, kind = name.rsplit(".", 1)
    # Grouped matmul stores [expert, in, out]. EP selects experts and EFSDP selects inputs.
    projections = {"gate_up_proj": ("w1", "w3"), "down_proj": ("w2",)}[kind]
    start = offsets[1]
    stop = start + local.shape[1]
    for expert, row in enumerate(local, start=offsets[0]):
        for projection, target in zip(projections, row.chunk(len(projections), dim=-1), strict=True):
            key = f"{prefix}.{expert}.{projection}.weight"
            weight = _read_expert_columns(read, key, (target.shape[1], width), start, stop, packed=key not in index)
            target.copy_(weight.T)


@torch.no_grad()
def load_kimi_shards(model: torch.nn.Module, checkpoint: str) -> None:
    from safetensors import safe_open
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

    root = Path(checkpoint)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    with ExitStack() as stack:
        files = {}

        def read(key: str) -> Any:
            shard = index[key]
            if shard not in files:
                files[shard] = stack.enter_context(safe_open(root / shard, framework="pt", device="cpu"))
            return files[shard].get_slice(key)

        for name, param in model.named_parameters():
            local = param
            offsets = (0,) * param.ndim
            if isinstance(param, DTensor):
                local = param.to_local()
                _, offsets = compute_local_shape_and_global_offset(param.shape, param.device_mesh, param.placements)
            if local.numel() == 0:
                continue
            if ".experts." in name and name not in index:
                if local.shape[2:] != param.shape[2:]:
                    raise ValueError("Kimi per-expert weights do not support output-axis sharding")
                _copy_experts(name, local, offsets, param.shape[1], read, index)
                continue
            source = read(name)
            shape = source.get_shape()
            # KDA checkpoints may pad the 96 decay heads to a 128-element tile.
            if name.endswith(".A_log") and shape == [128] and tuple(param.shape) == (96,):
                if torch.count_nonzero(source[96:]):
                    raise ValueError(f"Nonzero KDA padding in {name}")
            elif tuple(shape) != tuple(param.shape):
                raise ValueError(f"Invalid shape for {name}: {shape}, expected {param.shape}")
            slices = tuple(slice(start, start + size) for start, size in zip(offsets, local.shape, strict=True))
            local.copy_(source[slices])
