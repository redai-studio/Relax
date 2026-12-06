# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Pack native Bridge quantized expert components on their Actor owners."""

from collections import defaultdict
from math import prod

import torch
import torch.distributed as dist
from megatron.core import parallel_state as mpu

from relax.distributed.checkpoint_service.backends.shard_p2p.rectangle_batch import IPC_DTYPES


def supports_quantized_expert_source(source) -> bool:
    config = source.quantization_config or {}
    return (
        (config.get("format") == "mxfp4-pack-quantized" or config.get("quant_method") == "fp8")
        and bool(source.args.num_experts)
        and mpu.get_expert_tensor_parallel_world_size() == 1
        and not getattr(source.args, "use_megatron_fsdp", False)
    )


class QuantizedExpertSource:
    """Expose byte-sized coordinates of native weight and scale outputs."""

    def __init__(self, iterator) -> None:
        self.iterator = iterator
        self.selected = frozenset()
        self._recipes = {}
        self._replicas = tuple(dist.get_process_group_ranks(mpu.get_expert_data_parallel_group()))
        rank = dist.get_rank(dist.group.WORLD)
        buckets = getattr(iterator, "_source_expert_buckets", iterator._expert_buckets)
        self._families = defaultdict(set)
        self._owned = {}
        for bucket in buckets:
            for info in bucket:
                family, _, index = info.name.rpartition(".weight")
                if not index.isdigit():
                    continue
                self._families[family].add(info.name)
                if rank == self._replicas[0] == info.src_rank and info.name in iterator._vanilla_key_map:
                    self._owned[info.name] = info

    def complete_families(self, source_groups: dict, selected: set) -> list[set]:
        """Skip a projection on every EP rank together to preserve native
        gathers."""
        families = []
        for names in self._families.values():
            components = {hf for name in names for hf in source_groups.get(name, ())}
            if not names <= source_groups.keys():
                selected.difference_update(components)
            elif components:
                families.append(components)
        return families

    def _convert(self, info, weights, *, compiled: bool):
        value = weights[self.iterator._vanilla_key_map[info.name]].detach()
        if value.shape != tuple(info.shape) or value.dtype != torch.bfloat16 or not value.is_cuda:
            raise ValueError(f"Expert source differs from its BF16 inventory: {info.name}")
        for key, attribute in info.attrs.items():
            setattr(value, key, attribute)
        return self.iterator._bridge_converter.convert(info.name, value, compile_mxfp4=compiled)

    def catalogue(self, weights) -> tuple[list[dict], dict]:
        regions, groups = [], {}
        offsets = defaultdict(int)
        self._recipes = {}
        for name, info in sorted(self._owned.items()):
            if info.dtype != torch.bfloat16 or len(info.shape) != 2:
                continue
            outputs = self._convert(info, weights, compiled=False)
            if not outputs or any(
                ".experts." not in hf
                or tensor.ndim != 2
                or str(tensor.dtype) not in IPC_DTYPES
                or tensor.dtype == torch.bfloat16
                for hf, tensor in outputs
            ):
                continue
            components = defaultdict(set)
            for hf, _ in outputs:
                projection, _, part = hf.rpartition(".")
                components[projection].add(part)
            if any(
                parts not in ({"weight_packed", "weight_scale"}, {"weight", "scale"}, {"weight", "weight_scale_inv"})
                for parts in components.values()
            ):
                continue
            recipes = {}
            for hf, tensor in outputs:
                dtype, shape = str(tensor.dtype), list(tensor.shape)
                source = "quantized:" + dtype
                offset = offsets[source]
                offsets[source] += tensor.numel()
                recipes[hf] = (source, offset, shape, dtype)
                regions.append(
                    dict(
                        hf=hf,
                        source=source,
                        global_shape=shape,
                        offset=[0, 0],
                        shape=shape,
                        storage_offset=offset,
                        stride=shape[1],
                        dtype=dtype,
                        itemsize=tensor.element_size(),
                    )
                )
            self._recipes[name] = recipes
            groups[name] = sorted(recipes)
        return regions, groups

    def select(self, names) -> None:
        self.selected = frozenset(names & self._recipes.keys())

    def bind(self, weights) -> dict:
        if not self.selected:
            return {}
        if tuple(dist.get_process_group_ranks(mpu.get_expert_data_parallel_group())) != self._replicas:
            raise ValueError("Quantized expert replica ownership changed")
        sizes, buffers = {}, {}
        for name in sorted(self.selected):
            for source, offset, shape, dtype in self._recipes[name].values():
                end = offset + prod(shape)
                sizes[source] = max(end, sizes.get(source, (0, dtype))[0]), dtype
        device = weights[self.iterator._vanilla_key_map[min(self.selected)]].device
        for source, (size, dtype) in sizes.items():
            buffers[source] = torch.empty((1, size), device=device, dtype=IPC_DTYPES[dtype])
        for name in sorted(self.selected):
            recipes = self._recipes[name]
            outputs = dict(self._convert(self._owned[name], weights, compiled=True))
            if outputs.keys() != recipes.keys():
                raise ValueError(f"Quantized expert components changed: {name}")
            for hf, value in outputs.items():
                source, offset, shape, dtype = recipes[hf]
                if list(value.shape) != shape or str(value.dtype) != dtype:
                    raise ValueError(f"Quantized expert layout changed: {hf}")
                buffers[source][0, offset : offset + value.numel()].reshape(shape).copy_(value)
        return buffers
