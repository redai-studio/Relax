# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Place V4.1 SFT experts once from measured first-update traffic."""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def _placement(load: list[int], ep: int) -> list[int]:
    """Return physical-to-logical indices, retaining equal numbers of experts per shard."""
    if ep <= 0 or not load or len(load) % ep:
        raise ValueError("Expert counts must split evenly over EP ranks")
    width = len(load) // ep
    bins = [[] for _ in range(ep)]
    totals = [0] * ep
    for expert in sorted(range(len(load)), key=load.__getitem__, reverse=True):
        rank = min((i for i in range(ep) if len(bins[i]) < width), key=lambda i: (totals[i], len(bins[i]), i))
        bins[rank].append(expert)
        totals[rank] += load[expert]
    before = max(sum(load[i : i + width]) for i in range(0, len(load), width))
    if max(totals) >= before:
        return list(range(len(load)))
    return [expert for shard in bins for expert in shard]


def _ep_group(param: DTensor) -> dist.ProcessGroup:
    if not isinstance(param, DTensor):
        raise ValueError("Expert placement requires sharded DTensor weights")
    axes = [axis for axis, placement in enumerate(param.placements) if placement.is_shard(0)]
    if len(axes) != 1:
        raise ValueError("Expert placement requires one expert-sharded mesh dimension")
    return param.device_mesh.get_group(axes[0])


@torch.no_grad()
def _move(experts: torch.nn.Module, optimizer: torch.optim.Optimizer, order: list[int]) -> None:
    """Move full expert slots within an EP group, preserving the E-FSDP row split."""
    group = _ep_group(experts.gate_up_proj)
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    width = len(order) // size
    # Send in destination order. all_to_all_single delivers the rows in source order.
    send, dst = [], [0] * size
    for slot, expert in enumerate(order):
        if expert // width == rank:
            send.append(expert % width)
            dst[slot // width] += 1
    sources = [expert // width for expert in order[rank * width : (rank + 1) * width]]
    src = [sources.count(i) for i in range(size)]
    put = sorted(range(width), key=sources.__getitem__)
    device = experts.gate_up_proj.device
    send_idx = torch.tensor(send, dtype=torch.long, device=device)
    put_idx = torch.tensor(put, dtype=torch.long, device=device)
    for param in (experts.gate_up_proj, experts.down_proj):
        states = optimizer.state.get(param, {})
        moments = (states[k] for k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq") if k in states)
        for value in (param, *moments):
            local = value.to_local()
            payload = local.index_select(0, send_idx)
            received = torch.empty_like(payload)
            dist.all_to_all_single(received, payload, src, dst, group=group)
            local.index_copy_(0, put_idx, received)


def _record(load: torch.Tensor, gate: torch.nn.Module, inputs: tuple, output: tuple) -> None:
    ids = output[1].flatten().long()
    load.scatter_add_(0, ids, torch.ones_like(ids, dtype=load.dtype))


def _dispatch(slots: torch.Tensor, gate: torch.nn.Module, inputs: tuple, output: tuple) -> tuple:
    scores, ids = output
    return scores, slots.index_select(0, ids.flatten()).view_as(ids).to(ids.dtype)


class ExpertPlacement:
    """Calibrate once and temporarily restore logical order for all checkpoint writers."""

    def __init__(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer, cpu_group: dist.ProcessGroup) -> None:
        self.layers = [layer.ffn for layer in model.model.layers]
        self.optimizer = optimizer
        self.cpu_group = cpu_group
        if not isinstance(optimizer, torch.optim.AdamW):
            raise ValueError("Expert placement requires AdamW")
        first = self.layers[0].experts.gate_up_proj
        group = _ep_group(first)
        self.ep = dist.get_world_size(group)
        self.size = first.shape[0]
        if self.ep < 2 or self.size % self.ep:
            raise ValueError("Expert placement requires evenly sharded EP experts")
        for layer in self.layers:
            for weight in (layer.experts.gate_up_proj, layer.experts.down_proj):
                if (
                    _ep_group(weight) != group
                    or weight.shape[0] != self.size
                    or weight.to_local().shape[0] * self.ep != self.size
                ):
                    raise ValueError("Expert placement requires the same EP mesh on every layer")
        self.orders: list[tuple[list[int], list[int]]] = []
        self.counts = torch.zeros((len(self.layers), self.size), dtype=torch.int32, device=first.device)
        self.hooks = [
            layer.gate.register_forward_hook(partial(_record, row))
            for layer, row in zip(self.layers, self.counts, strict=True)
        ]

    @torch.no_grad()
    def after_update(self) -> None:
        if self.orders:
            return
        for handle in self.hooks:
            handle.remove()
        self.hooks.clear()
        # The only device-to-host transfer is at the calibration boundary, outside the steady-state loop.
        load = self.counts.cpu()
        del self.counts
        dist.all_reduce(load, group=self.cpu_group)
        plan = torch.empty_like(load)
        if dist.get_rank(self.cpu_group) == 0:
            for row, values in zip(plan, load.tolist(), strict=True):
                row.copy_(torch.tensor(_placement(values, self.ep), dtype=row.dtype))
        dist.broadcast(plan, src=dist.get_global_rank(self.cpu_group, 0), group=self.cpu_group)
        inverse = plan.argsort(dim=1)
        device_slots = inverse.to(self.layers[0].experts.gate_up_proj.device)
        self.orders = list(zip(plan.tolist(), inverse.tolist(), strict=True))
        self._exchange(restore=False)
        for layer, slots in zip(self.layers, device_slots, strict=True):
            self.hooks.append(layer.gate.register_forward_hook(partial(_dispatch, slots)))
        if dist.get_rank(self.cpu_group) == 0:
            width = self.size // self.ep
            before = load.view(len(self.layers), self.ep, width).sum(-1).amax(-1)
            after = load.gather(1, plan.long()).view(len(self.layers), self.ep, width).sum(-1).amax(-1)
            logger.info(
                "[fsdp_turbo] Rebalanced %d routed layers over EP %d, peak assignments %d -> %d",
                len(self.layers),
                self.ep,
                int(before.sum()),
                int(after.sum()),
            )

    def _exchange(self, *, restore: bool) -> None:
        for layer, (order, undo) in zip(self.layers, self.orders, strict=True):
            _move(layer.experts, self.optimizer, undo if restore else order)

    @contextmanager
    def checkpoint(self) -> Iterator[None]:
        if not self.orders:
            yield
            return
        self._exchange(restore=True)
        try:
            yield
        finally:
            self._exchange(restore=False)
