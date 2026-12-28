# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Frozen HY4 vision tower and patch merger, with grid-aware batching."""

from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from transformers.models.hy_v4.modeling_hy_v4 import HYV4RMSNorm
from transformers.models.siglip.modeling_siglip import SiglipEncoder, SiglipVisionConfig

from relax.utils.data.seqlen_balancing import lpt_partitions


class VisionTower(nn.Module):
    def __init__(self, cfg: Any):
        super().__init__()
        self.cfg = cfg
        d, p = cfg.hidden_size, cfg.patch_size
        self.edge = cfg.max_image_size // p
        self.embeddings = nn.Module()
        self.embeddings.patch_embedding = nn.Conv2d(3, d, p, stride=p)
        self.embeddings.position_embedding = nn.Embedding(self.edge**2 + 1, d)
        # The encoder is pre-LN SigLIP with exact GELU and non-causal SDPA.
        self.encoder = SiglipEncoder(
            SiglipVisionConfig(
                hidden_size=d,
                intermediate_size=cfg.intermediate_size,
                num_hidden_layers=cfg.num_hidden_layers,
                num_attention_heads=cfg.num_attention_heads,
                hidden_act="gelu",
                layer_norm_eps=cfg.rms_norm_eps,
                attn_implementation="sdpa",
            )
        )
        self.perceive = nn.Module()
        self.perceive.norm = HYV4RMSNorm(d, eps=cfg.rms_norm_eps)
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
                x = self.perceive.norm(self.encoder(x).last_hidden_state)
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
