# Copyright (c) 2026 Relax Authors. All Rights Reserved.
# Vision operations adapted from DeepSeek-V4.1-Flash-1017 (MIT). See NOTICE.

"""Frozen checkpoint-backed vision input for the first pipeline stage."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn

from .thd.images import HostImagePatches, pack_image_inputs


if TYPE_CHECKING:
    from collections.abc import Collection, Sequence


@lru_cache(maxsize=4)
def _weight_map(checkpoint: str) -> dict[str, str]:
    with (Path(checkpoint) / "model.safetensors.index.json").open() as source:
        return json.load(source)["weight_map"]


def load_frozen_weights(checkpoint: str, names: Collection[str], device: torch.device) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    index = _weight_map(checkpoint)
    by_shard: dict[str, list[str]] = defaultdict(list)
    for name in names:
        if name not in index:
            raise ValueError(f"Missing frozen DeepSeek V4.1 tensor {name!r} in {checkpoint}.")
        by_shard[index[name]].append(name)
    weights = {}
    for shard, shard_names in by_shard.items():
        with safe_open(Path(checkpoint) / shard, framework="pt", device="cpu") as source:
            for name in shard_names:
                weights[name] = source.get_tensor(name).to(device=device)
    return weights


@dataclass(frozen=True)
class VisionConfig:
    hidden_size: int
    num_attention_heads: int
    intermediate_size: int
    num_hidden_layers: int
    patch_size: int
    rope_theta: float
    downsample_ratio: int

    @classmethod
    def from_hf(cls, config: dict[str, Any]) -> VisionConfig:
        return cls(**{key: config[key] for key in cls.__dataclass_fields__})


def _can_fuse_vision(x: torch.Tensor) -> bool:
    return (
        not torch.is_grad_enabled()
        and x.is_cuda
        and x.device.index == torch.cuda.current_device()
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and 16 <= len(x) <= 65536
        and x.is_contiguous()
        and torch.cuda.get_device_capability(x.device) == (9, 0)
    )


class VisionRMSNorm(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.size(-1) == 1024
            and self.weight.device == x.device
            and self.weight.is_contiguous()
            and _can_fuse_vision(x)
        ):
            from .ops.kernels.vision import rms_norm

            return rms_norm(x, self.weight)
        x32 = x.float()
        return (self.weight.float() * (x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + 1e-6))).to(x.dtype)


class PatchEmbed(nn.Module):
    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.proj = nn.Linear(3 * config.patch_size**2, config.hidden_size)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        return self.proj(patches.flatten(1))


class VisionAttention(nn.Module):
    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.heads = config.num_attention_heads
        self.wqkv = nn.Linear(config.hidden_size, 3 * config.hidden_size)
        self.wo = nn.Linear(config.hidden_size, config.hidden_size)

    @staticmethod
    def _rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        first, second = x.float().chunk(2, dim=-1)
        return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1).to(x.dtype)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        qkv = self.wqkv(x)
        fused = (
            self.heads == 16
            and len(x) > 512
            and qkv.shape == (len(x), 3072)
            and cos.shape == sin.shape == (len(x), 1, 32)
            and cos.device == sin.device == qkv.device
            and cos.dtype == sin.dtype == torch.float32
            and cos.is_contiguous()
            and sin.is_contiguous()
            and _can_fuse_vision(qkv)
        )
        if fused:
            from .ops.kernels.vision import scaled_qkv

            q, k, v = scaled_qkv(qkv, cos, sin)
        else:
            q, k, v = (t.reshape(len(x), self.heads, -1) for t in qkv.chunk(3, dim=-1))
            q = self._rotary(q, cos, sin).transpose(0, 1)
            k = self._rotary(k, cos, sin).transpose(0, 1)
            v = v.transpose(0, 1)
        if len(x) <= 512:
            output = F.scaled_dot_product_attention(q, k, v)
        elif qkv.is_cuda and qkv.dtype == torch.bfloat16:
            # Match 3D math SDPA's split scaling and FP32 accumulation. All
            # patches are visible, so reuse K/V and tile only the query axis.
            with torch.autocast("cuda", enabled=False):
                if not fused:
                    scale = math.sqrt(1.0 / math.sqrt(q.size(-1)))
                    q, k, v = q.float() * scale, k.float() * scale, v.float()
                keys = k.transpose(1, 2)
                blocks = [torch.bmm(torch.bmm(rows, keys).softmax(-1), v) for rows in q.split(1024, dim=1)]
                output = torch.cat(blocks, dim=1).to(qkv.dtype)
        else:
            output = torch.cat([F.scaled_dot_product_attention(rows, k, v) for rows in q.split(512, dim=1)], dim=1)
        return self.wo(output.transpose(0, 1).reshape_as(x))


class VisionMLP(nn.Module):
    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.w1 = nn.Linear(config.hidden_size, 2 * config.intermediate_size, bias=False)
        self.w2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w1(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class VisionBlock(nn.Module):
    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.norm1 = VisionRMSNorm(config.hidden_size)
        self.attn = VisionAttention(config)
        self.norm2 = VisionRMSNorm(config.hidden_size)
        self.mlp = VisionMLP(config)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class VisionTransformer(nn.Module):
    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.config = config
        self.patch_embed = PatchEmbed(config)
        self.blocks = nn.ModuleList(VisionBlock(config) for _ in range(config.num_hidden_layers))
        self.norm = VisionRMSNorm(config.hidden_size)

    def forward(self, patches: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x = self.patch_embed(patches.to(self.patch_embed.proj.weight))
        dim = self.config.hidden_size // self.config.num_attention_heads // 2
        inv_freq = 1.0 / (self.config.rope_theta ** (torch.arange(0, dim, 2, device=x.device).float() / dim))
        y, z = torch.meshgrid(
            torch.arange(height, device=x.device), torch.arange(width, device=x.device), indexing="ij"
        )
        coords = torch.stack((y, z), dim=-1).reshape(-1, 2, 1).float()
        phase = (coords * inv_freq).flatten(1).unsqueeze(1)
        cos, sin = phase.cos(), phase.sin()
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm(x)


class VisionAligner(nn.Module):
    def __init__(self, config: VisionConfig, language_width: int) -> None:
        super().__init__()
        self.ratio = config.downsample_ratio
        self.w1 = nn.Linear(config.hidden_size * self.ratio**2, language_width)
        self.w2 = nn.Linear(language_width, language_width)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x = x.reshape(height, width, -1).permute(2, 0, 1)
        x = F.pad(x, (0, -width % self.ratio, 0, -height % self.ratio))
        rows = F.unfold(x.unsqueeze(0), self.ratio, stride=self.ratio).squeeze(0).transpose(0, 1)
        return self.w2(F.gelu(self.w1(rows)))


class VisionInput(nn.Module):
    def __init__(self, config: VisionConfig, language_width: int) -> None:
        super().__init__()
        self.vision = VisionTransformer(config)
        self.aligner = VisionAligner(config, language_width)
        self.image_start = nn.Parameter(torch.empty(language_width))
        self.image_end = nn.Parameter(torch.empty(language_width))
        self.image_newline = nn.Parameter(torch.empty(language_width))

    @torch.no_grad()
    def forward(self, patches: torch.Tensor, height: int, width: int) -> torch.Tensor:
        ratio = self.aligner.ratio
        rows = self.aligner(self.vision(patches, height, width), height, width)
        rows = rows.reshape(-(-height // ratio), -(-width // ratio), -1)
        rows = torch.cat((rows, self.image_newline.expand(len(rows), 1, -1)), dim=1)
        return torch.cat((self.image_start[None], rows.flatten(0, 1), self.image_end[None]), dim=0)


@dataclass
class VisionBatch:
    """One microbatch's owners, with features produced by the first nonempty
    batch in its window."""

    grids: list[tuple[int, int]]
    workers: list[int]
    local: dict[int, torch.Tensor] = field(default_factory=dict)
    pending: list[tuple[torch.Tensor, int, int, dict[int, torch.Tensor], int]] = field(default_factory=list)


def plan_vision_batches(
    data: Any, count: int, group: torch.distributed.ProcessGroup, pp_size: int, patch_size: int
) -> dict[int, VisionBatch]:
    """Move independent frozen image work into PP0's first 1F1B forward.

    PP0 posts its first receive for gradients after PP-1 warmup forwards. Bound
    the lookahead by that round trip. Each MB still exchanges and inserts its
    own projected rows when consumed, in the original order.
    """
    batches = data.micro_batch_indices
    samples = data.rollout_data.get("multimodal_train_inputs")
    if pp_size < 2 or count <= pp_size or not samples or batches is None or data.dummy_micro_batch_offsets:
        return {}
    start = data.offset + pp_size - 1
    stop = min(start + 2 * (pp_size - 1), data.offset + count)
    rank, size = group.rank(), group.size()
    window = {}
    images = []
    lengths = data.rollout_data["total_lengths"]
    budget = data.max_tokens_per_gpu
    if not budget:
        return {}
    for mb in range(start, stop):
        indices = batches[mb]
        items = [samples[idx] for idx in indices]
        if any(item and item["pixel_values"].device.type != "cpu" for item in items):
            return {}
        # Validate every grid, span and patch count on every rank before assigning work.
        packed = pack_image_inputs(
            items, [lengths[idx] for idx in indices], qkv_format="thd", is_pipeline_first_stage=True
        )
        if not packed:
            if mb == start:
                return {}
            continue
        grids = list(packed["image_grid_hws"])
        pixels = packed["pixel_values"]
        tensors = pixels.images if isinstance(pixels, HostImagePatches) else (pixels,)
        plan = window[mb] = VisionBatch(grids, [-1] * len(grids))
        for idx, (patches, (_, rows)) in enumerate(zip(tensors, packed["image_spans"], strict=True)):
            if patches.shape[1:] != (3, patch_size, patch_size):
                raise ValueError("DeepSeek V4.1 host patches must match the vision patch size.")
            images.append((len(patches), plan, idx, patches, rows))
    if len(window) < 2:
        return {}
    loads = [0] * size
    cached = [0] * size
    for n, plan, idx, patches, rows in sorted(images, key=lambda t: -t[0]):
        worker = loads.index(min(loads))
        loads[worker] += n * (n + 1024)
        if plan is not window[start]:
            # Bound future features by one local token budget. Every rank makes the same decision.
            cached[worker] += rows
            if cached[worker] > budget:
                return {}
        plan.workers[idx] = worker
        if worker == rank:
            h, w = plan.grids[idx]
            window[start].pending.append((patches, h, w, plan.local, idx))
    return window


def _vision_workers(
    grids: Sequence[tuple[int, int]], spans: Sequence[tuple[int, int]], rows: int, size: int
) -> list[int]:
    """Schedule whole images using host metadata shared by all TP x CP
    ranks."""
    # Linear projections plus quadratic attention. On the frozen BF16 tower
    # the measured costs of these terms are similar at about 1K patches.
    patches = [h * w for h, w in grids]
    loads = [0] * size
    workers = [0] * len(grids)
    for i in sorted(range(len(grids)), key=patches.__getitem__, reverse=True):
        start, length = spans[i]
        owner = (start + length // 2) // rows
        worker = min(range(size), key=lambda rank: (loads[rank], rank != owner))
        workers[i] = worker
        loads[worker] += patches[i] * (patches[i] + 1024)
    return workers


def _exchange_image_rows(
    group: torch.distributed.ProcessGroup,
    embeddings: torch.Tensor,
    spans: Sequence[tuple[int, int]],
    workers: Sequence[int],
    images: dict[int, torch.Tensor],
) -> dict[int, torch.Tensor]:
    """Send only the projected rows each sequence shard consumes, in span
    order."""
    rank, size, rows = group.rank(), group.size(), len(embeddings)
    outgoing: list[list[torch.Tensor]] = [[] for _ in range(size)]
    incoming: list[list[tuple[int, int]]] = [[] for _ in range(size)]
    local = {}
    exchange = False
    for i, ((start, length), src) in enumerate(zip(spans, workers, strict=True)):
        end = start + length
        for dst in range(start // rows, (end - 1) // rows + 1):
            lo, hi = max(start, dst * rows), min(end, (dst + 1) * rows)
            if src == dst:
                if rank == src:
                    local[i] = images[i][lo - start : hi - start]
                continue
            exchange = True
            if rank == src:
                outgoing[dst].append(images[i][lo - start : hi - start])
            if rank == dst:
                incoming[src].append((i, hi - lo))

    # Every rank computes this predicate from the full plan, including ranks
    # with no local sends or receives. No GPU count exchange is needed.
    if exchange:
        send_sizes = [sum(map(len, pieces)) for pieces in outgoing]
        recv_sizes = [sum(n for _, n in pieces) for pieces in incoming]
        send = (
            torch.cat([x for pieces in outgoing for x in pieces])
            if sum(send_sizes)
            else embeddings.new_empty((0, *embeddings.shape[1:]))
        )
        recv = embeddings.new_empty((sum(recv_sizes), *embeddings.shape[1:]))
        torch.distributed.all_to_all_single(recv, send, recv_sizes, send_sizes, group=group)
        offset = 0
        for pieces in incoming:
            for i, n in pieces:
                local[i] = recv[offset : offset + n]
                offset += n
    return local


class FrozenVisionInput:
    """Read-only base assets, independent of the trainable module and its
    optimizer/DCP state."""

    def __init__(self, checkpoint: str, config: dict[str, Any], language_width: int) -> None:
        self.checkpoint = checkpoint
        self.config = VisionConfig.from_hf(config)
        self.language_width = language_width
        self.module: VisionInput | None = None

    def release(self) -> None:
        self.module = None

    def _on_device(self, device: torch.device) -> VisionInput:
        if self.module is None or self.module.image_start.device != device:
            with torch.device("meta"):
                module = VisionInput(self.config, self.language_width)
            # assign=True preserves checkpoint dtypes, including FP32 norm weights.
            weights = load_frozen_weights(self.checkpoint, module.state_dict().keys(), device)
            module.load_state_dict(weights, strict=True, assign=True)
            self.module = module.requires_grad_(False).eval()
        return self.module

    def _encode(self, patches: torch.Tensor, h: int, w: int, embeddings: torch.Tensor) -> torch.Tensor:
        module = self._on_device(embeddings.device)
        scope = (
            torch.profiler.record_function(f"relax/vision/patches={h * w}")
            if torch.autograd._profiler_enabled()
            else nullcontext()
        )
        with scope:
            features = module(patches.to(embeddings.device, non_blocking=True), h, w)
        return features[:, None].to(embeddings.dtype)

    def merge(
        self,
        embeddings: torch.Tensor,
        pixel_values: torch.Tensor | HostImagePatches,
        grids: Sequence[tuple[int, int]],
        spans: Sequence[tuple[int, int]],
        global_start: int,
        group: torch.distributed.ProcessGroup | None = None,
        plan: VisionBatch | None = None,
    ) -> torch.Tensor:
        if embeddings.ndim != 3 or embeddings.shape[1] != 1 or len(spans) != len(grids):
            raise ValueError("DeepSeek V4.1 image spans require packed singleton-batch embeddings and one grid each.")
        expected_shape = (sum(h * w for h, w in grids), 3, self.config.patch_size, self.config.patch_size)
        if isinstance(pixel_values, HostImagePatches):
            if len(pixel_values.images) != len(grids) or any(
                x.shape != (h * w, *expected_shape[1:]) for x, (h, w) in zip(pixel_values.images, grids, strict=True)
            ):
                raise ValueError("DeepSeek V4.1 host patches must match each image grid.")
        elif tuple(pixel_values.shape) != expected_shape:
            raise ValueError(f"DeepSeek V4.1 image grids require patches of shape {expected_shape}.")
        previous_end = 0
        for (start, length), (height, width) in zip(spans, grids, strict=True):
            ratio = self.config.downsample_ratio
            expected_length = -(-height // ratio) * (-(-width // ratio) + 1) + 2
            if min(height, width) <= 0 or start < previous_end or length != expected_length:
                raise ValueError("DeepSeek V4.1 image spans must be ordered and match the downsampled grids.")
            previous_end = start + length
        rank = 0
        workers = None
        if group is not None and group.size() > 1:
            rank = group.rank()
            if global_start != rank * len(embeddings) or previous_end > group.size() * len(embeddings):
                raise ValueError("DeepSeek V4.1 vision DP needs contiguous TP x CP embedding shards in rank order.")
            workers = (
                plan.workers if plan is not None else _vision_workers(grids, spans, len(embeddings), group.size())
            )

        global_end = global_start + len(embeddings)
        if plan is not None:
            if workers is None or list(grids) != plan.grids:
                raise ValueError("Vision batch no longer matches the packed grids.")
            for patches, height, width, dst, i in plan.pending:
                dst[i] = self._encode(patches, height, width, embeddings)
            plan.pending.clear()
            images = plan.local
        else:
            images = {}
            patch_start = 0
            for i, ((start, length), (height, width)) in enumerate(zip(spans, grids, strict=True)):
                overlaps = start < global_end and start + length > global_start
                encode = workers[i] == rank if workers is not None else overlaps
                if encode:
                    if isinstance(pixel_values, HostImagePatches):
                        patches = pixel_values.images[i]
                    else:
                        patches = pixel_values[patch_start : patch_start + height * width]
                    images[i] = self._encode(patches, height, width, embeddings)
                patch_start += height * width

        if workers is not None:
            images = _exchange_image_rows(group, embeddings, spans, workers, images)
        if not images:
            return embeddings
        parts = []
        local_pos = 0
        for i, (start, length) in enumerate(spans):
            if i in images:
                low, high = max(global_start, start), min(global_end, start + length)
                replacement = images[i] if workers is not None else images[i][low - start : high - start]
                parts.extend((embeddings[local_pos : low - global_start], replacement))
                local_pos = high - global_start
        return torch.cat((*parts, embeddings[local_pos:]), dim=0)
