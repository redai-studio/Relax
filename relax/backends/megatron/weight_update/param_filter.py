# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Parameter selection and receiver bootstrap state for weight
synchronization."""

import re
from argparse import Namespace
from collections.abc import Sequence

import torch
import torch.distributed as dist


class WeightSyncFilter:
    def __init__(self, args: Namespace, model: Sequence[torch.nn.Module]) -> None:
        self.patterns = [re.compile(pattern) for pattern in getattr(args, "weight_sync_skip_params", None) or []]
        self._frozen_ple = getattr(args, "qwen38_skip_frozen_ple_sync", False) or getattr(
            args, "qwen4_skip_frozen_ple_sync", False
        )
        self._model = model
        self._fsdp_turbo = getattr(args, "train_backend", "megatron") == "fsdp_turbo"
        self.completed: set[str] = set()
        self.active = False

    def matches(self, name: str) -> bool:
        return any(pattern.search(name) for pattern in self.patterns)

    def should_skip(self, name: str) -> bool:
        return self.active and self.matches(name)

    def begin(self, consumers: Sequence[str], process_group: dist.ProcessGroup) -> None:
        if self._frozen_ple:
            from .ple_filter import frozen_ple_skip_pattern

            pattern = frozen_ple_skip_pattern(self._model, process_group, fsdp_turbo=self._fsdp_turbo)
            if pattern is not None:
                self.patterns.append(re.compile(pattern))
            self._frozen_ple = False
        self.active = False
        if self.patterns:
            # A source can discover a replacement independently of its TP peers.
            # All ranks must take the same branch before parameter collectives.
            ready = torch.tensor([all(role in self.completed for role in consumers)], dtype=torch.int32)
            dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=process_group)
            self.active = bool(ready.item())

    def complete(self, consumers: Sequence[str]) -> None:
        self.completed.update(consumers)

    def reset(self, consumer: str = "rollout") -> None:
        self.completed.discard(consumer)
