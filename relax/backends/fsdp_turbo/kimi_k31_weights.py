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


def _copy_experts(name: str, local: torch.Tensor, first: int, read: Any, index: dict[str, str]) -> None:
    prefix, kind = name.rsplit(".", 1)
    # HF uses [out, in] matrices. Grouped matmul stores [expert, in, out].
    projections = {"gate_up_proj": ("w1", "w3"), "down_proj": ("w2",)}[kind]
    for expert, row in enumerate(local, start=first):
        for projection, target in zip(projections, row.chunk(len(projections), dim=-1), strict=True):
            key = f"{prefix}.{expert}.{projection}.weight"
            if key in index:
                weight = read(key)[:]
            else:
                weight = unpack_mxfp4(read(key + "_packed")[:], read(key + "_scale")[:])
            if weight.T.shape != target.shape:
                raise ValueError(f"Invalid expert shape for {key}: {weight.shape}, expected {target.T.shape}")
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
                if local.shape[1:] != param.shape[1:]:
                    raise ValueError("Kimi per-expert weights require expert-axis sharding only")
                _copy_experts(name, local, offsets[0], read, index)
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
