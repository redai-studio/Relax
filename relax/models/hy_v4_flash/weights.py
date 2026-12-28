# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Read only owned HF slices.

The frozen lookup tables always come from the base checkpoint.
"""

import json
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from torch import Tensor

from .model import Stage
from .routing import Engram, gather_rows


def stacked_expert_shards(name: str, ep_size: int) -> int | None:
    """Each rank owns a contiguous slice of the leading expert dimension."""
    return ep_size if ".mlp.experts." in name else None


def gather_hf_weight(name: str, weight: torch.Tensor, ep: dist.ProcessGroup | None) -> torch.Tensor:
    """Restore contiguous expert rows when exporting actor weights to
    rollout."""
    if ep is None or ep.size() == 1 or stacked_expert_shards(name, ep.size()) is None:
        return weight
    return gather_rows(weight, ep)


def expert_order(loads: list[int], size: int) -> list[int]:
    """Assign the most frequently selected experts first, keeping equal shard
    sizes."""
    if (
        size < 1
        or not isinstance(loads, list)
        or not loads
        or len(loads) % size
        or any(type(v) is not int or v < 0 for v in loads)
    ):
        raise ValueError("Expected one nonnegative count per expert and equally sized EP shards")
    shards = [[] for _ in range(size)]
    totals = [0] * size
    for j in sorted(range(len(loads)), key=lambda j: -loads[j]):
        free = (r for r in range(size) if len(shards[r]) < len(loads) // size)
        rank = min(free, key=lambda r: (totals[r], len(shards[r]), r))
        shards[rank].append(j)
        totals[rank] += loads[j]
    return [j for shard in shards for j in sorted(shard)]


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
        # Only the frozen encoder uses SigLIP names. The checkpoint and
        # exported vision weights keep their original HY4 names.
        tensors = {
            key.removeprefix("encoder.")
            .replace(".layer_norm1.", ".input_layernorm.")
            .replace(".layer_norm2.", ".post_attention_layernorm.")
            .replace(".out_proj.", ".o_proj.")
            .replace(".fc1.", ".dense_h_to_4h.")
            .replace(".fc2.", ".dense_4h_to_h."): value
            for key, value in tower.state_dict().items()
        }
        if {"vit." + name for name in tensors} != {k for k in self.index if k.startswith("vit.")}:
            raise ValueError("HY4 vision checkpoint keys do not match tower")
        for name, dest in tensors.items():
            src = self.read("vit." + name)
            if src.shape != dest.shape:
                raise ValueError(f"HY4 vision tensor mismatch: {name}")
            dest.copy_(src)

    @torch.no_grad()
    def load(self, stage: Stage, ep_rank: int = 0, ep_size: int = 1, expert_loads: dict | None = None) -> None:
        # Permute *all* expert-indexed rows together once, before the first
        # optimizer update. DCP and HF exports are then self-contained.
        orders = {}
        if expert_loads is not None:
            layers = {str(i) for i, kind in enumerate(stage.cfg.mlp_layer_types) if kind == "sparse"}
            if not isinstance(expert_loads, dict) or set(expert_loads) != layers:
                raise ValueError("HY4 expert counts must cover every sparse layer")
            for key, counts in expert_loads.items():
                order = expert_order(counts, ep_size)
                if len(order) != stage.cfg.n_routed_experts:
                    raise ValueError("HY4 expert count width mismatch")
                orders[f"model.layers.{key}.mlp"] = torch.tensor(order, dtype=torch.long, device="cpu")
        for name, dest in stage.state_dict(keep_vars=True).items():
            order = orders.get(name.rsplit(".", 2)[0])
            if stacked_expert_shards(name, ep_size) is not None:
                width = dest.size(0)
                lo, hi = ep_rank * width, (ep_rank + 1) * width
                if order is None:
                    src = self.read(name, lo, hi)
                else:
                    # The CPU safetensors mapping is lazy. Gather only owned rows.
                    src = self.read(name).index_select(0, order[lo:hi])
                if width * ep_size != stage.cfg.n_routed_experts:
                    raise ValueError("Expert shard size mismatch")
            elif order is not None and name.endswith((".gate.weight", ".gate.e_score_correction_bias")):
                src = self.read(name).index_select(0, order)
            else:
                src = self.read(name)
            if src.shape != dest.shape:
                raise ValueError(f"Hy4 checkpoint mismatch for {name}: {src.shape} vs {dest.shape}")
            dest.copy_(src)
