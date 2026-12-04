# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Parameter selection and receiver bootstrap state for weight
synchronization."""

import re
from argparse import Namespace
from collections.abc import Sequence

import torch
import torch.distributed as dist


# These sources participate in multi-input exports. Keep their complete
# conversion groups rather than infer immutability from a single frozen input.
_MULTI_INPUT_SOURCE = re.compile(
    r"(?:^|\.)(?:linear_q_down_proj|linear_kv_down_proj|linear_kv_proj|linear_wkv|linear_wgate|"
    r"q_a_proj|kv_a_proj_with_mqa|wq_a|wkv|wgate)\."
    r"|(?:^|\.)alpha_(?:pre|post|res)$"
)


class WeightSyncFilter:
    def __init__(self, args: Namespace, model: Sequence[torch.nn.Module]) -> None:
        self.patterns = [re.compile(pattern) for pattern in getattr(args, "weight_sync_skip_params", None) or []]
        self._auto_frozen = getattr(args, "skip_frozen_parameter_sync", False)
        self._qwen38 = getattr(args, "qwen38_skip_frozen_ple_sync", False) or self._auto_frozen
        self._args = args
        self._model = model
        self._fsdp_turbo = getattr(args, "train_backend", "megatron") == "fsdp_turbo"
        self.frozen_names: set[str] = set()
        self.completed: set[str] = set()
        self.active = False

    def matches(self, name: str) -> bool:
        return name in self.frozen_names or any(pattern.search(name) for pattern in self.patterns)

    def should_skip(self, name: str) -> bool:
        return self.active and self.matches(name)

    def begin(self, consumers: Sequence[str], process_group: dist.ProcessGroup) -> None:
        if self._auto_frozen:
            self.select_frozen_parameters(process_group)
        if self._qwen38:
            from relax.models.qwen3_8.weight_sync import frozen_ple_skip_pattern

            pattern = frozen_ple_skip_pattern(self._model, process_group, fsdp_turbo=self._fsdp_turbo)
            if pattern is not None:
                self.patterns.append(re.compile(pattern))
            self._qwen38 = False
        self.active = False
        if self.patterns or self.frozen_names:
            # A source can discover a replacement independently of its TP peers.
            # All ranks must take the same branch before parameter collectives.
            ready = torch.tensor([all(role in self.completed for role in consumers)], dtype=torch.int32)
            dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=process_group)
            self.active = bool(ready.item())

    def select_frozen_parameters(self, process_group: dist.ProcessGroup) -> None:
        if not self._auto_frozen:
            return
        if self._fsdp_turbo:
            weights = ((name, param) for chunk in self._model for name, param in chunk.named_parameters())
        else:
            from .common import named_params_and_buffers

            weights = named_params_and_buffers(self._args, self._model)
        # Read live Parameters, never detached CPU snapshots or mutable buffers.
        local = {name: param.requires_grad for name, param in weights if isinstance(param, torch.nn.Parameter)}
        states = [None] * dist.get_world_size(group=process_group)
        dist.all_gather_object(states, local, group=process_group)
        frozen = {name for state in states for name, trainable in state.items() if not trainable}
        trainable = {name for state in states for name, trainable in state.items() if trainable}
        self.frozen_names = {
            name
            for name in frozen - trainable
            # LoRA bases may carry a changing merged delta, including for raw consumers.
            if ".to_wrap." not in name and not _MULTI_INPUT_SOURCE.search(name)
        }
        self._auto_frozen = False

    def complete(self, consumers: Sequence[str]) -> None:
        self.completed.update(consumers)

    def reset(self, consumer: str = "rollout") -> None:
        self.completed.discard(consumer)
