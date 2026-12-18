# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Packed Hy4 attention.

Every pooling window and RoPE sequence starts at a document boundary.
"""

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


class Norm(nn.Module):
    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x.float(), (x.size(-1),), eps=self.eps).to(x.dtype) * self.weight


def rotate(x: Tensor, angles: Tensor) -> Tensor:
    pairs = angles.size(-1)
    plain, tail = x.split((x.size(-1) - 2 * pairs, 2 * pairs), -1)
    a, b = tail.float().unflatten(-1, (pairs, 2)).unbind(-1)
    c, s = angles.cos().to(x.dtype).float(), angles.sin().to(x.dtype).float()
    rot = torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)
    return torch.cat((plain, rot.to(x.dtype)), -1)


class Indexer(nn.Module):
    def __init__(self, cfg: Any) -> None:
        super().__init__()
        d, n = cfg.index_head_dim, cfg.index_n_heads
        self.group = cfg.compressed_indexer_compress_ratio
        self.limit = cfg.compressed_indexer_group_topk
        self.query_projection = nn.Linear(cfg.q_lora_rank, d * n, bias=False)
        self.head_weight_projection = nn.Linear(cfg.hidden_size, n, bias=False)
        self.token_key_projection = nn.Linear(cfg.hidden_size, d, bias=False)
        self.token_key_norm = Norm(d, cfg.rms_norm_eps)
        self.key_gate_projection = nn.Linear(d, d, bias=False, dtype=torch.float32)
        self.key_value_projection = nn.Linear(d, d, bias=False, dtype=torch.float32)
        self.intra_group_ape = nn.Parameter(torch.zeros(self.group, d, dtype=torch.float32))
        self.key_norm = Norm(d, cfg.rms_norm_eps).float()
        self.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x: Tensor, q: Tensor, angles: Tensor) -> Tensor | None:
        # All causal keys fit. Avoid scoring when the selection is known exactly.
        if x.size(0) <= self.limit * self.group:
            return None
        g = self.group
        end = x.size(0) // g * g
        keys = self.token_key_norm(self.token_key_projection(x[:end])).view(-1, g, self.intra_group_ape.size(-1))
        keys = keys.to(self.key_gate_projection.weight.dtype)
        gate = (self.key_gate_projection(keys) + self.intra_group_ape).softmax(1)
        pooled = self.key_norm((gate * self.key_value_projection(keys)).sum(1)).to(x.dtype)
        pooled = rotate(pooled, angles[:end:g]).float()
        query = rotate(self.query_projection(q).view(len(q), -1, pooled.size(-1)), angles[:, None]).float()
        weights = self.head_weight_projection(x).float()
        groups = torch.arange(len(x), device=x.device) // g
        closed = torch.arange(len(pooled), device=x.device)
        masks = []
        for start in range(0, len(x), 256):
            part = slice(start, start + 256)
            score = (query[part] @ pooled.T).relu()
            score = torch.bmm(weights[part, None], score).squeeze(1)
            own = groups[part, None]
            score.masked_fill_(closed >= own, -torch.inf)
            selected = score.argsort(dim=-1, descending=True, stable=True)[:, : self.limit - 1]
            keep = torch.zeros((len(selected), len(pooled) + 1), device=x.device, dtype=torch.bool)
            keep.scatter_(1, selected, True)
            keep.scatter_(1, own, True)
            masks.append(keep)
        return torch.cat(masks)


class Attention(nn.Module):
    def __init__(self, cfg: Any, layer: int) -> None:
        super().__init__()
        kind = cfg.layer_types[layer]
        windowed = kind == "sliding_attention"
        self.window = cfg.sliding_window if windowed else None
        # Transformers may normalize layer_types without renaming the checkpoint's RoPE keys.
        if kind == "indexed_attention" and kind not in cfg.rope_parameters:
            kind = "deepseek_sparse_attention"
        self.theta = cfg.rope_parameters[kind]["rope_theta"]
        self.heads = cfg.swa_num_attention_heads if windowed else cfg.num_attention_heads
        self.nope = cfg.swa_qk_nope_head_dim if windowed else cfg.qk_nope_head_dim
        self.rope = cfg.swa_qk_rope_head_dim if windowed else cfg.qk_rope_head_dim
        self.v = cfg.swa_v_head_dim if windowed else cfg.v_head_dim
        h, q, kv = cfg.hidden_size, cfg.q_lora_rank, cfg.kv_lora_rank
        self.q_a_proj = nn.Linear(h, q, bias=False)
        self.q_a_layernorm = Norm(q, cfg.rms_norm_eps)
        self.q_b_proj = nn.Linear(q, self.heads * (self.nope + self.rope), bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(h, kv + self.rope, bias=False)
        self.kv_a_layernorm = Norm(kv, cfg.rms_norm_eps)
        self.kv_b_proj = nn.Linear(kv, self.heads * (self.nope + self.v), bias=False)
        self.linear_gate = nn.Linear(h, self.heads * self.v, bias=False)
        self.o_proj = nn.Linear(self.heads * self.v, h, bias=False)
        self.post_proj_norm = Norm(h, cfg.rms_norm_eps)
        self.learnable_sink_param = nn.Parameter(torch.zeros(self.heads, dtype=torch.float32))
        self.compressed_indexer = None if windowed else Indexer(cfg)

    def attend(self, q: Tensor, k: Tensor, v: Tensor, keep: Tensor) -> Tensor:
        logits = (q.transpose(0, 1) @ k.permute(1, 2, 0)).float() * q.size(-1) ** -0.5
        logits.masked_fill_(~keep, -torch.inf)
        sink = self.learnable_sink_param[:, None, None].expand(-1, len(q), 1)
        probs = torch.cat((logits, sink), -1).softmax(-1)[..., :-1].to(v.dtype)
        return (probs @ v.transpose(0, 1)).transpose(0, 1)

    def document(self, x: Tensor, coordinates: Tensor | None = None) -> Tensor:
        length = len(x)
        pos = torch.arange(length, device=x.device)
        freq = self.theta ** (-torch.arange(0, self.rope, 2, device=x.device, dtype=torch.float32) / self.rope)
        if coordinates is None:
            angles = pos[:, None] * freq
        else:
            # HY4 interleaves height and width pairs into the temporal frequencies.
            columns = torch.arange(len(freq), device=x.device)
            axes = torch.where(columns < 30, columns % 3, 0)
            angles = coordinates[:, axes] * freq
        latent_q = self.q_a_layernorm(self.q_a_proj(x))
        q = rotate(self.q_b_proj(latent_q).view(length, self.heads, -1), angles[:, None])
        kv = self.kv_a_proj_with_mqa(x)
        latent = self.kv_a_layernorm(kv[:, : -self.rope])
        plain, v = self.kv_b_proj(latent).view(length, self.heads, -1).split((self.nope, self.v), -1)
        rope = rotate(kv[:, -self.rope :], angles)
        k = torch.cat((plain, rope[:, None].expand(-1, self.heads, -1)), dim=-1)
        mask = self.compressed_indexer(x, latent_q, angles) if self.compressed_indexer is not None else None
        chunks = []
        for i in range(0, length, 128):
            end = min(i + 128, length)
            start = max(0, i - self.window + 1) if self.window else 0
            diff = pos[i:end, None] - pos[start:end]
            keep = diff >= 0
            if self.window:
                keep &= diff < self.window
            if mask is not None:
                keep &= mask[i:end, pos[start:end] // self.compressed_indexer.group]
            args = (q[i:end], k[start:end], v[start:end], keep)
            if not self.window and length > 2048 and torch.is_grad_enabled():
                # During outer layer recomputation, bound the saved probability matrices
                # to one query tile. Pass views instead of closing over mutable indices.
                chunks.append(checkpoint(self.attend, *args, use_reentrant=False, preserve_rng_state=False))
            else:
                chunks.append(self.attend(*args))
        out = torch.cat(chunks).flatten(1) * self.linear_gate(x).sigmoid()
        return self.post_proj_norm(self.o_proj(out))

    def forward(self, x: Tensor, lengths: tuple[int, ...], coordinates: Tensor | None = None) -> Tensor:
        positions = coordinates.split(lengths) if coordinates is not None else (None,) * len(lengths)
        return torch.cat(
            [self.document(doc, pos) for doc, pos in zip(x.split(lengths), positions, strict=True) if len(doc)]
        )
