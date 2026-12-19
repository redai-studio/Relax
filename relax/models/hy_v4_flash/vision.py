# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Frozen HY4 vision tower and patch merger, using the native checkpoint
names."""

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn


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

    @torch.no_grad()
    def forward(self, pixels: Tensor, layout: tuple) -> Tensor:
        p = self.cfg.patch_size
        conv = self.embeddings.patch_embedding
        patches = conv(pixels.to(conv.weight).reshape(-1, 3, p, p)).flatten(1)
        positions = torch.arange(1, self.edge**2 + 1, device=patches.device)
        grid = self.embeddings.position_embedding(positions).reshape(1, self.edge, self.edge, -1)
        grid = grid.permute(0, 3, 1, 2).float()
        outputs = []
        offset = 0
        for spans in layout:
            for _, h, w in spans:
                scale = ((h + 0.1) / self.edge, (w + 0.1) / self.edge)
                pos = F.interpolate(grid, scale_factor=scale, mode=self.cfg.interpolate_mode, align_corners=False)
                x = patches[offset : offset + h * w].unsqueeze(0) + pos.permute(0, 2, 3, 1).reshape(1, h * w, -1).to(
                    patches.dtype
                )
                offset += h * w
                for block in self.layers:
                    x = block(x)
                dtype = x.dtype
                x = x.float()
                x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.cfg.rms_norm_eps)
                x = self.perceive.norm.weight * x.to(dtype)
                merged = self.perceive.proj(x.reshape(-1, h, w, x.shape[-1]).permute(0, 3, 1, 2))
                newline = self.perceive.image_newline[None, :, None, None].expand(1, -1, h // 2, 1)
                outputs.append(torch.cat((merged, newline), -1).flatten(2).squeeze(0).T)
        if offset != len(patches) or not outputs:
            raise ValueError("HY4 pixel count does not match image layout")
        return torch.cat(outputs)
