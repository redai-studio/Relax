# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Optional two-stage collectives for Kimi dense FSDP groups on dual-die
NPUs."""

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_collectives import DefaultAllGather, DefaultReduceScatter


class _PairwiseGather(DefaultAllGather):
    def __init__(self, side: dist.ProcessGroup, pair: dist.ProcessGroup) -> None:
        self.side = side
        self.pair = pair

    def __call__(
        self, output_tensor: torch.Tensor, input_tensor: torch.Tensor, group: dist.ProcessGroup, async_op: bool = False
    ) -> dist.Work | None:
        if group.size() != self.side.size() * self.pair.size():
            return super().__call__(output_tensor, input_tensor, group, async_op)
        # A row-major device mesh preserves global rank order after the second gather.
        buf = input_tensor.new_empty(2 * input_tensor.numel())
        dist.all_gather_single(buf, input_tensor.view(-1), group=self.pair)
        return dist.all_gather_single(output_tensor.view(-1), buf, group=self.side, async_op=async_op)


class _PairwiseScatter(DefaultReduceScatter):
    def __init__(self, side: dist.ProcessGroup, pair: dist.ProcessGroup) -> None:
        self.side = side
        self.pair = pair

    def __call__(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        group: dist.ProcessGroup,
        op: dist.ReduceOp,
        async_op: bool = False,
    ) -> dist.Work | None:
        if group.size() != self.side.size() * self.pair.size():
            return super().__call__(output_tensor, input_tensor, group, op, async_op)
        buf = output_tensor.new_empty(2 * output_tensor.numel())
        dist.reduce_scatter_single(buf, input_tensor.view(-1), group=self.side, op=op)
        return dist.reduce_scatter_single(output_tensor.view(-1), buf, group=self.pair, op=op, async_op=async_op)


def configure_pairwise_fsdp(turbo: torch.nn.Module, world_size: int, device_type: str) -> None:
    """Split world-sized collectives only.

    Leave smaller expert groups on native FSDP.
    """
    if world_size != dist.get_world_size(dist.group.WORLD) or world_size % 2:
        raise ValueError("Kimi pairwise FSDP requires an even, full-world FSDP group")
    mesh = init_device_mesh(device_type, (world_size // 2, 2), mesh_dim_names=("side", "pair"))
    side, pair = mesh.get_group("side"), mesh.get_group("pair")
    gather = _PairwiseGather(side, pair)
    scatter = _PairwiseScatter(side, pair)
    installed = False
    for module in turbo.model.modules():
        if isinstance(module, FSDPModule):
            module.set_custom_all_gather(gather)
            module.set_custom_reduce_scatter(scatter)
            installed = True
    if not installed:
        raise ValueError("Kimi pairwise collectives require native FSDP modules")
    # FSDPTurbo's gradient clipping also reduces dense DTensor norms over the world.
    turbo._relax_norm_groups = (side, pair)
