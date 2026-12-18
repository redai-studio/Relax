# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Read only owned HF slices.

The frozen lookup tables always come from the base checkpoint.
"""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor

from .model import Stage
from .routing import Engram


class Weights:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]

    def read(self, name: str, start: int = 0, stop: int | None = None) -> Tensor:
        path = (self.root / self.index[name]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Unsafe checkpoint shard path")
        with safe_open(path, framework="pt", device="cpu") as reader:
            return reader.get_slice(name)[start:stop]

    def bind_tables(self, stage: Stage) -> None:
        for name, layer in stage.named_modules():
            if not isinstance(layer, Engram):
                continue
            device = layer.value_proj.weight.device
            size = layer.group.size() if layer.group is not None else 1
            rank = layer.group.rank() if layer.group is not None else 0
            width = (layer.rows + size - 1) // size
            lo, hi = rank * width, min((rank + 1) * width, layer.rows)
            table = self.read(name + ".multi_head_embedding.embedding.weight", lo, hi)
            lookup = self.read(name + ".lookup_table")
            layer.bind(lookup.to(device), table.to(device))

    @torch.no_grad()
    def load_vision(self, tower: torch.nn.Module) -> None:
        tensors = tower.state_dict()
        if {"vit." + name for name in tensors} != {k for k in self.index if k.startswith("vit.")}:
            raise ValueError("HY4 vision checkpoint keys do not match tower")
        for name, dest in tensors.items():
            src = self.read("vit." + name)
            if src.shape != dest.shape:
                raise ValueError(f"HY4 vision tensor mismatch: {name}")
            dest.copy_(src)

    @torch.no_grad()
    def load(self, stage: Stage, ep_rank: int = 0, ep_size: int = 1) -> None:
        for name, dest in stage.state_dict(keep_vars=True).items():
            if ".mlp.experts." in name:
                width = dest.size(0)
                src = self.read(name, ep_rank * width, (ep_rank + 1) * width)
                if width * ep_size != stage.cfg.n_routed_experts:
                    raise ValueError("Expert shard size mismatch")
            else:
                src = self.read(name)
            if src.shape != dest.shape:
                raise ValueError(f"Hy4 checkpoint mismatch for {name}: {src.shape} vs {dest.shape}")
            dest.copy_(src)
