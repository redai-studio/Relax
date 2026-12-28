# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Packed Hy4 attention.

Every pooling window and RoPE sequence starts at a document boundary.
"""

from typing import Any, NamedTuple

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


PACKED_TOKEN_LIMIT = 17408


def join_rows(parts: list[Tensor]) -> Tensor:
    """Avoid a full activation copy for a single document or tile."""
    return parts[0] if len(parts) == 1 else torch.cat(parts)


class SequencePacking(NamedTuple):
    positions: Tensor
    cp: dist.ProcessGroup
    history: Tensor | None


class Norm(nn.Module):
    def __init__(self, size: int, eps: float, packed: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps
        self.packed = packed

    def forward(self, x: Tensor) -> Tensor:
        if self.packed and x.is_cuda and x.dtype == torch.bfloat16:
            # Keep the BF16 rounding point before the learned scale.
            return torch.nn.functional.rms_norm(x, (x.size(-1),), eps=self.eps) * self.weight
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def rotate(x: Tensor, angles: Tensor) -> Tensor:
    pairs = angles.size(-1)
    plain, tail = x.split((x.size(-1) - 2 * pairs, 2 * pairs), -1)
    a, b = tail.float().unflatten(-1, (pairs, 2)).unbind(-1)
    c, s = angles.cos(), angles.sin()
    rot = torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2)
    return torch.cat((plain, rot.to(x.dtype)), -1)


class Indexer(nn.Module):
    def __init__(self, cfg: Any, packed: bool = False) -> None:
        super().__init__()
        d, n = cfg.index_head_dim, cfg.index_n_heads
        self.packed = packed
        self.group = cfg.compressed_indexer_compress_ratio
        self.limit = cfg.compressed_indexer_group_topk
        self.query_projection = nn.Linear(cfg.q_lora_rank, d * n, bias=False)
        self.head_weight_projection = nn.Linear(cfg.hidden_size, n, bias=False)
        self.token_key_projection = nn.Linear(cfg.hidden_size, d, bias=False)
        self.token_key_norm = Norm(d, cfg.rms_norm_eps, packed)
        self.key_gate_projection = nn.Linear(d, d, bias=False, dtype=torch.float32)
        self.key_value_projection = nn.Linear(d, d, bias=False, dtype=torch.float32)
        self.intra_group_ape = nn.Parameter(torch.zeros(self.group, d, dtype=torch.float32))
        self.key_norm = Norm(d, cfg.rms_norm_eps, packed).float()
        self.requires_grad_(False)

    def pool(self, keys: Tensor) -> Tensor:
        groups = keys.view(-1, self.group, keys.size(-1)).to(self.key_gate_projection.weight.dtype)
        gate = (self.key_gate_projection(groups) + self.intra_group_ape).softmax(1)
        return self.key_norm((gate * self.key_value_projection(groups)).sum(1)).to(keys.dtype)

    @torch.no_grad()
    def forward(self, x: Tensor, q: Tensor, angles: Tensor) -> Tensor | None:
        # All causal keys fit. Avoid scoring when the selection is known exactly.
        if x.size(0) <= self.limit * self.group:
            return None
        g = self.group
        end = x.size(0) // g * g
        keys = self.token_key_norm(self.token_key_projection(x[:end]))
        pooled = rotate(self.pool(keys), angles[:end:g])
        query = rotate(self.query_projection(q).view(len(q), -1, pooled.size(-1)), angles[:, None])
        query, pooled = query.float(), pooled.float()
        weights = self.head_weight_projection(x).float() * (query.size(1) ** -0.5) * (query.size(2) ** -0.5)
        groups = torch.arange(len(x), device=x.device) // g
        closed = torch.arange(len(pooled), device=x.device)
        keep = torch.zeros((len(x), len(pooled) + 1), device=x.device, dtype=torch.bool)
        # Before the first eviction all past groups fit. Stable ties among
        # masked columns fill the remaining slots from the left.
        prefix = self.limit * g
        keep[:prefix, : self.limit - 1] = True
        # No query in a tile can see any later group. Keep FP32 scoring,
        # including its reduction order, for ties at the selection boundary.
        tile = 1024 if self.packed and len(x) <= PACKED_TOKEN_LIMIT else 256
        for start in range(prefix, len(x), tile):
            end = min(len(x), start + tile)
            width = (end - 1) // g
            part = slice(start, end)
            score = (query[part] @ pooled[:width].T).relu_()
            score = torch.bmm(weights[part, None], score).squeeze(1)
            score.masked_fill_(closed[:width] >= groups[part, None], -torch.inf)
            selected = score.argsort(dim=-1, descending=True, stable=True)[:, : self.limit - 1]
            keep[part].scatter_(1, selected, True)
        keep.scatter_(1, groups[:, None], True)
        return keep


class _GatedOutput(torch.autograd.Function):
    """Reuse the BF16 gate and projected output during layer recomputation."""

    @staticmethod
    def forward(ctx, x, attended, gate_weight, out_weight, cache):
        if "gated_output" in cache:
            gate, result = cache.pop("gated_output")
        else:
            gate = (x @ gate_weight.T).sigmoid()
            result = (attended * gate) @ out_weight.T
            cache["gated_output"] = gate, result
        ctx.save_for_backward(x, attended, gate_weight, out_weight, gate)
        return result

    @staticmethod
    def backward(ctx, grad):
        x, attended, gate_weight, out_weight, gate = ctx.saved_tensors
        hidden_grad = grad @ out_weight
        dgate = torch.ops.aten.sigmoid_backward(hidden_grad * attended, gate)
        return dgate @ gate_weight, hidden_grad * gate, dgate.T @ x, grad.T @ (gate * attended), None


class Attention(nn.Module):
    def __init__(self, cfg: Any, layer: int, packed: bool = False) -> None:
        super().__init__()
        kind = cfg.layer_types[layer]
        windowed = kind == "sliding_attention"
        self.window = cfg.sliding_window if windowed else None
        # SGLang exposes a flat sparse default and keeps the per-layer settings separately.
        rope = getattr(cfg, "layer_rope_parameters", None) or cfg.rope_parameters
        # Transformers may normalize layer_types without renaming the checkpoint's RoPE keys.
        if kind == "indexed_attention" and kind not in rope:
            kind = "deepseek_sparse_attention"
        self.theta = rope[kind]["rope_theta"]
        self.heads = cfg.swa_num_attention_heads if windowed else cfg.num_attention_heads
        self.nope = cfg.swa_qk_nope_head_dim if windowed else cfg.qk_nope_head_dim
        self.rope = cfg.swa_qk_rope_head_dim if windowed else cfg.qk_rope_head_dim
        # Match HF's FP32 CPU frequency initialization, even for meta construction.
        with torch.device("cpu"):
            exponent = torch.arange(0, self.rope, 2, dtype=torch.float32) / self.rope
            self._inv_freq = 1.0 / (self.theta**exponent)
            # Precompute the interleaved T/H/W gather once. Unlike materializing
            # all three frequency planes this costs only one index per pair.
            section = (
                rope[kind].get("mrope_section") or rope.get("mrope_section") or getattr(cfg, "mrope_section", None)
            )
            if section is not None and (len(section) != 3 or 2 * sum(section) != self.rope):
                raise ValueError("mrope_section must cover the HY4 rotary dimension")
            self._axes = torch.zeros(len(exponent), dtype=torch.long)
            for axis in (1, 2):
                count = section[axis] if section is not None else len(exponent) // 3
                self._axes[axis : 3 * count : 3] = axis
        self.v = cfg.swa_v_head_dim if windowed else cfg.v_head_dim
        h, q, kv = cfg.hidden_size, cfg.q_lora_rank, cfg.kv_lora_rank
        self.q_a_proj = nn.Linear(h, q, bias=False)
        self.q_a_layernorm = Norm(q, cfg.rms_norm_eps, packed)
        self.q_b_proj = nn.Linear(q, self.heads * (self.nope + self.rope), bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(h, kv + self.rope, bias=False)
        self.kv_a_layernorm = Norm(kv, cfg.rms_norm_eps, packed)
        self.kv_b_proj = nn.Linear(kv, self.heads * (self.nope + self.v), bias=False)
        self.linear_gate = nn.Linear(h, self.heads * self.v, bias=False)
        self.o_proj = nn.Linear(self.heads * self.v, h, bias=False)
        self.post_proj_norm = Norm(h, cfg.rms_norm_eps, packed)
        self.learnable_sink_param = nn.Parameter(torch.zeros(self.heads, dtype=torch.float32))
        self.compressed_indexer = None if windowed else Indexer(cfg, packed)

    def attend(self, q: Tensor, k: Tensor, v: Tensor, keep: Tensor) -> Tensor:
        logits = (q.transpose(0, 1) @ k.permute(1, 2, 0)).float() * q.size(-1) ** -0.5
        logits.masked_fill_(~keep, -torch.inf)
        sink = self.learnable_sink_param[:, None, None].expand(-1, len(q), 1)
        probs = torch.cat((logits, sink), -1).softmax(-1)[..., :-1].to(v.dtype)
        return (probs @ v.transpose(0, 1)).transpose(0, 1)

    def _latent(self, x: Tensor, pos: Tensor, coordinates: Tensor | None):
        length = x.size(0)
        if self._inv_freq.device != x.device:
            self._inv_freq = self._inv_freq.to(x.device)
            self._axes = self._axes.to(x.device)
        freq = self._inv_freq
        if coordinates is None:
            angles = pos[:, None] * freq
        else:
            angles = coordinates[:, self._axes] * freq
        latent_q = self.q_a_layernorm(self.q_a_proj(x))
        query = self.q_b_proj(latent_q).view(length, self.heads, -1)
        kv = self.kv_a_proj_with_mqa(x)
        latent = self.kv_a_layernorm(kv[:, : -self.rope])
        rope = rotate(kv[:, -self.rope :], angles)
        return query, latent, rope, latent_q, angles

    def _project(self, x: Tensor, pos: Tensor, coordinates: Tensor | None, *, packed: bool = False):
        query, latent, rope, latent_q, angles = self._latent(x, pos, coordinates)
        projected = self.kv_b_proj(latent).view(len(x), self.heads, -1)
        if packed and self.heads % 8 == 0:
            from .qkv import PackedQKV

            q, k, v = PackedQKV.apply(query, projected, rope, angles)
        else:
            q = rotate(query, angles[:, None])
            plain, v = projected.split((self.nope, self.v), -1)
            k = torch.cat((plain, rope[:, None].expand(-1, self.heads, -1)), dim=-1)
        return q, k, v, latent_q, angles

    def document(self, x: Tensor, coordinates: Tensor | None = None) -> Tensor:
        length = len(x)
        pos = torch.arange(length, device=x.device)
        q, k, v, latent_q, angles = self._project(x, pos, coordinates)
        mask = self.compressed_indexer(x, latent_q, angles) if self.compressed_indexer is not None else None
        chunks = []
        tile = 128
        for i in range(0, length, tile):
            end = min(i + tile, length)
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
        return self._gated_output(x, join_rows(chunks).flatten(1), None)

    def _flash(self, q, k, v, cu, longest, cache):
        from .fa4 import Flash4

        return Flash4.apply(q, k, v, self.learnable_sink_param, cu, longest, self.window, None, cache, None)

    def _gated_output(self, x, out, cache):
        if cache is not None:
            projected = _GatedOutput.apply(x, out, self.linear_gate.weight, self.o_proj.weight, cache)
        else:
            projected = self.o_proj(out * self.linear_gate(x).sigmoid())
        return self.post_proj_norm(projected)

    def packed(
        self, x: Tensor, positions: Tensor, cu: Tensor, longest: int, coordinates: Tensor | None, cache=None
    ) -> Tensor:
        # Use a single set of projections across documents without mixing their attention.
        q, k, v, _, _ = self._project(x, positions, coordinates, packed=True)
        out = self._flash(q, k, v, cu, longest, cache)
        return self._gated_output(x, out.flatten(1), cache)

    def indexed_packed(self, x, lengths, coordinates, packing, cache=None):
        from .fa4 import Flash4

        pos, _, _ = packing
        q, k, v, latent, angles = self._project(x, pos, coordinates, packed=True)
        sparse = self.compressed_indexer
        limit = sparse.limit * sparse.group
        short = []
        blocks = []
        base = 0
        for j, n in enumerate(lengths):
            if n <= limit:
                short.append((j, base, n))
                blocks.append(None)
            else:
                sl = slice(base, base + n)
                name = ("index", j)
                if cache is not None and name in cache:
                    mask = cache.pop(name)
                else:
                    mask = sparse(x[sl], latent[sl], angles[sl])
                    if cache is not None:
                        cache[name] = mask
                blocks.append(
                    Flash4.apply(q[sl], k[sl], v[sl], self.learnable_sink_param, None, n, None, mask, cache, j)
                )
            base += n
        if short:

            def select(t):
                return torch.cat([t[start : start + n] for j, start, n in short])

            small = [n for j, start, n in short]
            cum = torch.tensor([0, *small], device=x.device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
            vals = self._flash(select(q), select(k), select(v), cum, max(small), cache)
            for (j, _, _), block in zip(short, vals.split(small), strict=True):
                blocks[j] = block
        return self._gated_output(x, join_rows(blocks).flatten(1), cache)

    def forward(
        self, x: Tensor, lengths: tuple[int, ...], coordinates: Tensor | None = None, packing=None, replay=None
    ) -> Tensor:
        if isinstance(packing, SequencePacking):
            from .sequence_cp import sequence_attention

            return sequence_attention(self, x, lengths, coordinates, packing.positions, packing.cp, replay)
        if (
            packing is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and (self.nope, self.rope, self.v) == (192, 64, 256)
            and (self.window or self.compressed_indexer.group == 4)
        ):
            # A layer-local reentrant checkpoint owns the dictionary. Bound
            # retained activations to the normal 256K / CP16 shard size plus
            # alignment. A long document can occupy an entire rank by itself.
            cache = replay if len(x) <= PACKED_TOKEN_LIMIT else None
            pos, cu, longest = packing
            if self.window or longest <= self.compressed_indexer.limit * self.compressed_indexer.group:
                return self.packed(x, pos, cu, longest, coordinates, cache)
            return self.indexed_packed(x, lengths, coordinates, packing, cache)
        positions = coordinates.split(lengths) if coordinates is not None else (None,) * len(lengths)
        return join_rows(
            [self.document(doc, pos) for doc, pos in zip(x.split(lengths), positions, strict=True) if len(doc)]
        )
