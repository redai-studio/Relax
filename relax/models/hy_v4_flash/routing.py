# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Owner-routed frozen rows and latent experts.

All ranks participate, including empty owners.
"""

from bisect import bisect_left, bisect_right
from functools import lru_cache
from itertools import accumulate
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn


def exchange(x: Tensor, send: list[int], recv: list[int], group: dist.ProcessGroup) -> Tensor:
    if x.is_cuda:
        from megatron.core.tensor_parallel.mappings import all_to_all

        return all_to_all(group, x, recv, send)
    # MCore allocates variable-split outputs on the current CUDA device.
    from torch.distributed.nn.functional import all_to_all_single

    return all_to_all_single(x.new_empty((sum(recv), *x.shape[1:])), x.contiguous(), recv, send, group)


class _UnsortedTopK:
    """Keep HY4's reduction order in both checkpoint passes."""

    @staticmethod
    def get_replay_topk(scores, topk, num_groups, group_topk, default_compute_topk):
        return scores.topk(topk, dim=1, sorted=False)


def route_experts(logits, bias, topk, scale, indices):
    from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function

    weights, chosen = topk_routing_with_score_function(
        logits,
        topk,
        score_function="sigmoid",
        expert_bias=bias,
        dense_output=True,
        router_replay=_UnsortedTopK,
        precomputed_indices=indices,
    )
    # MCore skips normalization for a single selected expert.
    if topk == 1:
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20)
    return weights * scale, chosen


class Dispatch:
    """Route flattened assignments, remembering the order for the reverse
    exchange."""

    def __init__(self, ids: Tensor, per_rank: int, group: dist.ProcessGroup | None) -> None:
        self.group = group
        distributed = group is not None and group.size() > 1
        if distributed:
            counts = torch.zeros(group.size(), device=ids.device, dtype=torch.long)
            counts.scatter_add_(0, ids // per_rank, torch.ones_like(ids))
            incoming = torch.empty_like(counts)
            dist.all_to_all_single(incoming, counts, group=group)
            # c10d needs host split sizes. Submit the small copy before sorting
            # and wait only for that copy, never for the subsequent GPU work.
            splits = torch.stack((counts, incoming)).to("cpu", non_blocking=True)
            ready = torch.cuda.current_stream(ids.device).record_event() if ids.is_cuda else None
        self.order = ids.argsort()
        local = ids[self.order] % per_rank
        if distributed:
            if ready is not None:
                ready.synchronize()
            self.send, self.recv = splits.tolist()
            local = exchange(local, self.send, self.recv, group)
        self.local = local

    def dispatch(self, x: Tensor) -> Tensor:
        x = x[self.order]
        return exchange(x, self.send, self.recv, self.group) if hasattr(self, "send") else x

    def combine(self, x: Tensor) -> Tensor:
        if hasattr(self, "send"):
            x = exchange(x, self.recv, self.send, self.group)
        return torch.empty_like(x).index_copy_(0, self.order, x)


def inverse(order):
    return torch.empty_like(order).scatter_(
        0, order, torch.arange(order.numel(), device=order.device, dtype=order.dtype)
    )


def _gather(x, group):
    result = x.new_empty(group.size() * len(x), *x.shape[1:])
    dist.all_gather_into_tensor(result, x.contiguous(), group=group)
    return result


class _GatherInput(torch.autograd.Function):
    """Exchange unexpanded inputs and reduce in the original top-k order."""

    @staticmethod
    def forward(ctx, x, rows, route, inv, inv2, k):
        ctx.route, ctx.k = route, k
        ctx.save_for_backward(inv, inv2)
        return _gather(x, route.group).index_select(0, rows // k)

    @staticmethod
    def backward(ctx, grad):
        inv, inv2 = ctx.saved_tensors
        route = ctx.route
        sent = exchange(grad.index_select(0, inv2), route.recv, route.send, route.group)
        dx = sent.index_select(0, inv).view(-1, ctx.k, grad.size(1)).sum(1)
        return dx, None, None, None, None, None


class _ReplayMix(torch.autograd.Function):
    """Reuse the combined forward value, recompute expert and score
    gradients."""

    @staticmethod
    def forward(ctx, out, scores, value, route, inv, inv2, rows):
        ctx.route = route
        ctx.save_for_backward(out, scores, inv, inv2, rows)
        return value

    @staticmethod
    def backward(ctx, grad):
        out, scores, inv, inv2, rows = ctx.saved_tensors
        route = ctx.route
        gathered = _gather(grad, route.group)
        weights = _gather(scores, route.group)
        if out.is_cuda:
            from .mix import combine_grads

            dout, dp = combine_grads(out, weights, rows, gathered)
        else:
            dy = gathered.index_select(0, rows // scores.size(1))
            dout = (weights.flatten()[rows, None] * dy).to(out.dtype)
            dp = (out.float() * dy.float()).sum(-1)
        # Empty owners must also return one scalar per incoming assignment.
        sent = exchange(dp.index_select(0, inv2), route.recv, route.send, route.group)
        ds = sent.index_select(0, inv).view_as(scores)
        return dout, ds, None, None, None, None, None


def _engram_update(key, query, value, scales):
    dot = (key.float() * query.float()).sum(-1) * key.size(-1) ** -0.5
    gate = (dot.sign() * dot.abs().clamp_min(1e-6).sqrt()).sigmoid().unsqueeze(-1)
    return (gate + scales.float()) * value[:, None].float()


@lru_cache(maxsize=1)
def _compiled_engram():
    return torch.compile(_engram_update, dynamic=True, fullgraph=True)


class Engram(nn.Module):
    """Only projections and norms train.

    Frozen owner rows never enter DDP buckets.
    """

    def __init__(self, cfg: Any, layer: int, group: dist.ProcessGroup | None) -> None:
        super().__init__()
        self.cfg, self.layer, self.group = cfg, layer, group
        sizes = [s for order in cfg.engram_layer_head_vocab_sizes[str(layer)] for s in order]
        self.rows = sum(sizes)
        self.boundaries = list(accumulate(sizes, initial=0))
        self.register_buffer("moduli", torch.tensor(sizes, device="cpu"), persistent=False)
        self.register_buffer("offsets", self.moduli.cumsum(0) - self.moduli, persistent=False)
        dim = cfg.engram_n_embed_per_ngram // cfg.engram_n_head_per_ngram
        width, hidden = len(sizes) * dim, cfg.hidden_size
        self.lookup_per_head_norms = nn.ModuleList(nn.RMSNorm(dim) for _ in sizes)
        self.key_projs = nn.ModuleList(nn.Linear(width, hidden) for _ in range(cfg.hc_mult))
        self.norm_key = nn.ModuleList(nn.RMSNorm(hidden) for _ in self.key_projs)
        self.norm_query = nn.ModuleList(nn.RMSNorm(hidden) for _ in self.key_projs)
        self.value_proj = nn.Linear(width, hidden)
        self.unified_pre_gamma = nn.Parameter(torch.ones(hidden))
        self.unified_per_hc_scales = nn.ParameterList(nn.Parameter(torch.zeros(hidden)) for _ in self.key_projs)

    def bind(self, lookup: Tensor, weights: Tensor) -> None:
        if lookup.ndim != 1 or self.cfg.engram_pad_id >= lookup.numel():
            raise ValueError("Invalid Engram vocabulary map")
        size = self.group.size() if self.group is not None else 1
        self.block = (self.rows + size - 1) // size
        rank = self.group.rank() if self.group is not None else 0
        if weights.shape != (
            min(self.block, self.rows - rank * self.block),
            self.lookup_per_head_norms[0].weight.numel(),
        ):
            raise ValueError("Invalid Engram owner slice")
        # A hash head occupies a fixed interval. Only heads that cross a
        # shard boundary need a duplicate request to another owner.
        self.head_slices = []
        offsets = []
        width = 0
        for i in range(size):
            start = bisect_right(self.boundaries, i * self.block) - 1
            stop = bisect_left(self.boundaries, min((i + 1) * self.block, self.rows))
            self.head_slices.append(slice(start, stop))
            offsets.append(width - start)
            width += stop - start
        self.head_offsets = torch.tensor(offsets, device=weights.device)
        self.lookup, self.table = lookup.long(), weights.detach()
        self.moduli = self.moduli.to(weights.device)
        self.offsets = self.offsets.to(weights.device)
        rng = np.random.default_rng(self.cfg.engram_seed + 10007 * self.layer)
        high = np.iinfo(np.int64).max // (int(lookup.max()) + 1) // 2
        factors = rng.integers(0, high, size=self.cfg.engram_max_ngram_size, dtype=np.int64)
        self.factors = torch.as_tensor(2 * factors + 1, device=weights.device)

    def hash_ids(self, ids: Tensor, pos: Tensor) -> Tensor:
        pad = self.cfg.engram_pad_id
        tokens = self.lookup[torch.where(ids < self.lookup.numel(), ids, pad)]
        mixed = (tokens[0] if tokens.ndim == 2 else tokens) * self.factors[0]
        hashes = []
        for i in range(1, self.cfg.engram_max_ngram_size):
            previous = torch.where(pos >= i, tokens[i] if tokens.ndim == 2 else tokens.roll(i), self.lookup[pad])
            mixed = mixed ^ (previous * self.factors[i])
            hashes.append(mixed)
        return (
            torch.stack(hashes, -1).repeat_interleave(self.cfg.engram_n_head_per_ngram, -1) % self.moduli
            + self.offsets
        )

    @staticmethod
    def norm(x: Tensor, norms: nn.ModuleList) -> Tensor:
        weights = torch.stack([n.weight for n in norms])
        return (F.rms_norm(x.float(), (x.size(-1),)) * weights.float()).to(x.dtype)

    def _packed_lookup(self, rows: Tensor, lengths: list[int]) -> Tensor:
        """Exchange fixed head spans using host CP lengths, without reading
        CUDA counts."""
        widths = [s.stop - s.start for s in self.head_slices]
        send = [len(rows) * w for w in widths]
        rank = self.group.rank()
        recv = [n * widths[rank] for n in lengths]
        requests = torch.cat([rows[:, s].T.flatten() for s in self.head_slices])
        local = exchange(requests, send, recv, self.group) - rank * self.block
        # The duplicate from a boundary head can be outside the local table.
        values = self.table[local.clamp_(0, len(self.table) - 1)]
        values = exchange(values, recv, send, self.group)
        # Select the true owner on device. No reduction or capacity truncation.
        index = self.head_offsets[rows // self.block] + torch.arange(rows.size(1), device=rows.device)
        return values[index * len(rows) + torch.arange(len(rows), device=rows.device)[:, None]]

    def _lookup(self, ids: Tensor, pos: Tensor, dtype: torch.dtype, owner_tokens: list[int] | None = None) -> Tensor:
        rows = self.hash_ids(ids, pos)
        if owner_tokens is not None and len(owner_tokens) > 1:
            emb = self._packed_lookup(rows, owner_tokens).to(dtype)
        else:
            route = Dispatch(rows.flatten(), self.block, self.group)
            emb = route.combine(self.table[route.local]).view(*rows.shape, -1).to(dtype)
        if self.cfg.engram_fp8_embedding:
            limit = torch.finfo(torch.float8_e4m3fn).max
            scale = emb.abs().amax(-1, keepdim=True).clamp_min(1e-12) / limit
            emb = (emb / scale).clamp(-limit, limit).to(torch.float8_e4m3fn).to(emb.dtype) * scale
        return emb

    def forward(self, streams: Tensor, ids: Tensor, pos: Tensor, replay: dict | None = None) -> Tensor:
        # The table is frozen. Replay only the exchanged rows, before the
        # first trainable normalization. All owners skip the same collective.
        if replay is not None and "engram" in replay:
            emb = replay.pop("engram")
        else:
            emb = self._lookup(ids, pos, streams.dtype, replay.get("owner_tokens") if replay is not None else None)
            if replay is not None:
                replay["engram"] = emb
        x = self.norm(emb, self.lookup_per_head_norms).flatten(-2)
        key = self.norm(torch.stack([p(x) for p in self.key_projs], 1), self.norm_key)
        query = self.norm(streams, self.norm_query)
        value = F.rms_norm(self.value_proj(x), (streams.size(-1),)) * self.unified_pre_gamma
        scales = torch.stack(list(self.unified_per_hc_scales))
        fuse = (
            _compiled_engram()
            if streams.is_cuda and streams.dtype == torch.bfloat16 and replay is not None
            else _engram_update
        )
        update = fuse(key, query, value, scales)
        ids = ids[0] if ids.ndim == 2 else ids
        masked = ids == self.cfg.engram_pad_id
        if hasattr(self.cfg, "image_token_id"):
            masked = masked | (ids == self.cfg.image_token_id)
        return update.masked_fill(masked[:, None, None], 0).to(streams.dtype)


class Experts(nn.Module):
    def __init__(self, cfg: Any, group: dist.ProcessGroup | None) -> None:
        super().__init__()
        size = group.size() if group is not None else 1
        if cfg.n_routed_experts % size:
            raise ValueError("Expert count must divide evenly across EP")
        self.group, self.limit = group, cfg.swiglu_limit
        n, d, m = cfg.n_routed_experts // size, cfg.routed_expert_hidden_size, cfg.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(n, 2 * m, d))
        self.down_proj = nn.Parameter(torch.empty(n, d, m))
        for param in self.parameters():
            param.allreduce = False

    def forward(self, x: Tensor, ids: Tensor, scores: Tensor, replay: dict | None = None) -> Tensor:
        n = self.down_proj.size(0)

        fast = (
            replay is not None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.size(-1) == 1536
            and ids.size(-1) == 16
            and scores.ndim == 2
            and self.gate_up_proj.size(1) == 3072
            and x.shape[0] > 0
        )
        buffer = replay.get("ep_buffer") if replay is not None else None
        if buffer is not None:
            from relax.models.common.deepep_expanded import ExpandedDispatch

            from .deepep import Combine
            from .mix import Swi

            if not fast or n * self.group.size() != 512:
                raise ValueError("HY4 DeepEP requires the BF16 fused MoE layout")
            tokens, prob, handle = ExpandedDispatch.apply(
                buffer, x, ids, scores.contiguous(), 512, replay.get("ep_sms", 0), replay, None
            )
            ends = handle.psum_num_recv_tokens_per_expert
        else:
            # The replay belongs to this layer and this microbatch only. Reuse integer
            # routing metadata during recomputation, never activations or scores.
            if replay is not None and "expert" in replay:
                route, order, ends, counts = replay["expert"]
            else:
                route = Dispatch(ids.flatten(), n, self.group)
                order = route.local.argsort()
                counts = torch.zeros(n, dtype=torch.int32, device=x.device)
                counts.scatter_add_(0, route.local, torch.ones_like(route.local, dtype=torch.int32))
                ends = counts.cumsum(0, dtype=torch.int32)

                if replay is not None:
                    replay["expert"] = route, order, ends, counts
        gather = replay is not None and replay.get("gather_ep", False)
        if (fast or gather) and buffer is None:
            if fast:
                from .mix import Expand, Mix, Permute, Swi

            if replay is not None and "permutations" in replay:
                inv, inv2 = replay["permutations"]
            else:
                inv, inv2 = inverse(route.order), inverse(order)
                if replay is not None:
                    replay["permutations"] = inv, inv2
            if gather:
                if "source_rows" not in replay:
                    rows = route.order.int() + self.group.rank() * ids.numel()
                    received = exchange(rows, route.send, route.recv, route.group)
                    replay["source_rows"] = received.index_select(0, order)
                rows = replay["source_rows"]
                if torch.is_grad_enabled() and x.is_cuda:
                    replay["mix"].prefetch()
                tokens = _GatherInput.apply(x, rows, route, inv, inv2, ids.size(-1))
            else:
                routed = Expand.apply(x, route.order, inv, ids.size(-1))
                if hasattr(route, "send"):
                    routed = exchange(routed, route.send, route.recv, route.group)
                tokens = Permute.apply(routed, order, inv2)
        elif buffer is None:
            tokens = route.dispatch(x.repeat_interleave(ids.size(-1), 0))[order]

        def project(data: Tensor, weights: Tensor) -> Tensor:
            if data.is_cuda:
                return F.grouped_mm(data, weights.transpose(1, 2), offs=ends)
            return torch.cat(
                [F.linear(chunk, w) for chunk, w in zip(data.split(counts.tolist()), weights, strict=True)]
            )

        if tokens.size(0) == 0:
            # Keep both all-to-alls and both parameter gradient hooks live on an empty owner.
            anchor = (self.gate_up_proj[0, 0, 0] + self.down_proj[0, 0, 0]) * 0.0
            out = tokens + anchor
        elif fast:
            out = project(Swi.apply(project(tokens, self.gate_up_proj), self.limit), self.down_proj)
        else:
            gate, up = project(tokens, self.gate_up_proj).chunk(2, -1)
            out = project(F.silu(gate.clamp(max=self.limit)) * up.clamp(-self.limit, self.limit), self.down_proj)
        if buffer is not None:
            return Combine.apply(out, prob, buffer, handle, replay)
        if gather and torch.is_grad_enabled():
            saved = replay.pop("mix")
            value = saved.restore() if x.is_cuda else saved
            return _ReplayMix.apply(out, scores.contiguous(), value, route, inv, inv2, rows)
        if fast:
            values = Permute.apply(out, inv2, order)
            if hasattr(route, "send"):
                values = exchange(values, route.recv, route.send, route.group)
            result = Mix.apply(values, scores.contiguous(), inv)
        else:
            values = route.combine(torch.empty_like(out).index_copy_(0, order, out)).view(*ids.shape, x.size(-1))
            result = (values.float() * scores[..., None]).sum(1).to(x.dtype)
        if gather:
            from .offload import StagedTensor

            replay["mix"] = StagedTensor(result, replay["copies"]) if x.is_cuda else result
        return result
