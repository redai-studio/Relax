# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Frozen HY4 vision tower and patch merger, using the native checkpoint
names."""

from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn

from relax.utils.data.seqlen_balancing import lpt_partitions


class VisionBlock(nn.Module):
    def __init__(self, cfg: Any):
        super().__init__()
        d = cfg.hidden_size
        self.heads = cfg.num_attention_heads
        self.input_layernorm = nn.LayerNorm(d, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(d, eps=cfg.rms_norm_eps)
        self.self_attn = nn.Module()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self.self_attn, name, nn.Linear(d, d))
        self.mlp = nn.Module()
        self.mlp.dense_h_to_4h = nn.Linear(d, cfg.intermediate_size)
        self.mlp.dense_4h_to_h = nn.Linear(cfg.intermediate_size, d)

    def forward(self, x: Tensor) -> Tensor:
        a = self.self_attn
        y = self.input_layernorm(x)
        q, k, v = (proj(y).unflatten(-1, (self.heads, -1)).transpose(1, 2) for proj in (a.q_proj, a.k_proj, a.v_proj))
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(-2)
        x = x + a.o_proj(y)
        return x + self.mlp.dense_4h_to_h(F.gelu(self.mlp.dense_h_to_4h(self.post_attention_layernorm(x))))


class VisionTower(nn.Module):
    def __init__(self, cfg: Any):
        super().__init__()
        self.cfg = cfg
        d, p = cfg.hidden_size, cfg.patch_size
        self.edge = cfg.max_image_size // p
        self.embeddings = nn.Module()
        self.embeddings.patch_embedding = nn.Conv2d(3, d, p, stride=p)
        self.embeddings.position_embedding = nn.Embedding(self.edge**2 + 1, d)
        self.layers = nn.ModuleList(VisionBlock(cfg) for _ in range(cfg.num_hidden_layers))
        self.perceive = nn.Module()
        self.perceive.norm = nn.RMSNorm(d, eps=cfg.rms_norm_eps)
        self.perceive.proj = nn.Sequential(
            nn.Conv2d(d, d * 4, 2, stride=2), nn.GELU(), nn.Conv2d(d * 4, cfg.out_hidden_size, 1)
        )
        self.perceive.image_newline = nn.Parameter(torch.empty(cfg.out_hidden_size))
        self.requires_grad_(False)

    def _encode(self, pixels, shapes, indices):
        """Batch equal grids without allowing attention across images."""
        p = self.cfg.patch_size
        conv = self.embeddings.patch_embedding
        positions = torch.arange(1, self.edge**2 + 1, device=conv.weight.device)
        grid = self.embeddings.position_embedding(positions).reshape(1, self.edge, self.edge, -1)
        grid = grid.permute(0, 3, 1, 2).float()
        groups = {}
        for i in indices:
            groups.setdefault(shapes[i], []).append(i)
        outputs = {}
        for (h, w), group in groups.items():
            scale = ((h + 0.1) / self.edge, (w + 0.1) / self.edge)
            pos = F.interpolate(grid, scale_factor=scale, mode=self.cfg.interpolate_mode, align_corners=False)
            pos = pos.permute(0, 2, 3, 1).reshape(1, h * w, -1).to(conv.weight.dtype)
            # Bound the transient activations even for many small screenshots.
            batch = max(1, 4096 // (h * w))
            for start in range(0, len(group), batch):
                ids = group[start : start + batch]
                patches = torch.cat([pixels[i] for i in ids]).to(conv.weight)
                x = conv(patches.reshape(-1, 3, p, p)).reshape(len(ids), h * w, -1) + pos
                for block in self.layers:
                    x = block(x)
                dtype = x.dtype
                x = x.float()
                x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.cfg.rms_norm_eps)
                x = self.perceive.norm.weight * x.to(dtype)
                merged = self.perceive.proj(x.reshape(-1, h, w, x.shape[-1]).permute(0, 3, 1, 2))
                newline = self.perceive.image_newline[None, :, None, None].expand(len(ids), -1, h // 2, 1)
                features = torch.cat((merged, newline), -1).flatten(2).transpose(1, 2)
                outputs.update(zip(ids, features.unbind(), strict=True))
        return torch.cat([outputs[i] for i in indices])

    @torch.no_grad()
    def forward(self, pixels: Tensor, layout: tuple, cp: dist.ProcessGroup | None = None) -> Tensor:
        shapes = [(h, w) for spans in layout for _, h, w in spans]
        sizes = [h * w for h, w in shapes]
        if not sizes or sum(sizes) != len(pixels):
            raise ValueError("HY4 pixel count does not match image layout")
        parts = pixels.split(sizes)
        if cp is None or cp.size() == 1:
            return self._encode(parts, shapes, range(len(shapes)))

        bins = lpt_partitions(sizes, min(len(shapes), cp.size()))
        bins.extend([] for _ in range(cp.size() - len(bins)))
        # Include a newline per merged row. Empty ranks still join the gather.
        lengths = [h // 2 * (w // 2 + 1) for h, w in shapes]
        counts = [sum(lengths[i] for i in group) for group in bins]
        local = self.perceive.image_newline.new_zeros(max(counts), self.cfg.out_hidden_size)
        rank = cp.rank()
        if bins[rank]:
            local[: counts[rank]].copy_(self._encode(parts, shapes, bins[rank]))
        gathered = local.new_empty(cp.size() * len(local), local.shape[1])
        dist.all_gather_into_tensor(gathered, local, group=cp)
        ordered = [None] * len(shapes)
        for buf, group, count in zip(gathered.chunk(cp.size()), bins, counts, strict=True):
            for i, part in zip(group, buf[:count].split([lengths[j] for j in group]), strict=True):
                ordered[i] = part
        return torch.cat(ordered)
