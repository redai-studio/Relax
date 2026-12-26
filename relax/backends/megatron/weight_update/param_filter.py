# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Parameter selection and receiver bootstrap state for weight
synchronization."""

import re
from argparse import Namespace
from collections.abc import Sequence

import torch
import torch.distributed as dist


class WeightSyncFilter:
    def __init__(self, args: Namespace, model: Sequence[torch.nn.Module], *, preloaded_ple: bool = False) -> None:
        self._preloaded_ple = preloaded_ple
        self.patterns: list[re.Pattern[str]] = []
        self._frozen_qwen_ple = args.qwen_ple_skip_frozen_sync
        self._hf_ple = getattr(args, "rollout_load_frozen_ple_from_hf", False)
        self._model = model
        self._fsdp_turbo = args.train_backend == "fsdp_turbo"
        self.completed: set[str] = set()
        self.active = False

    def should_skip(self, name: str) -> bool:
        return self.active and any(pattern.search(name) for pattern in self.patterns)

    def begin(self, consumers: Sequence[str], process_group: dist.ProcessGroup) -> None:
        if self._hf_ple:
            from .qwen_ple_filter import frozen_hf_ple_skip_pattern

            self.patterns.append(re.compile(frozen_hf_ple_skip_pattern(self._model, process_group)))
            self._hf_ple = False
        if self._frozen_qwen_ple:
            from .qwen_ple_filter import frozen_qwen_ple_skip_pattern

            pattern = frozen_qwen_ple_skip_pattern(self._model, process_group, fsdp_turbo=self._fsdp_turbo)
            if pattern is not None:
                self.patterns.append(re.compile(pattern))
            elif self._preloaded_ple:
                raise ValueError("Qwen4 PLE preloading requires a frozen CPU table")
            self._frozen_qwen_ple = False
        self.active = False
        if self.patterns:
            # A source can discover a replacement independently of its TP peers.
            # All ranks must take the same branch before parameter collectives.
            initialized = all(
                role in self.completed or (self._preloaded_ple and role == "rollout") for role in consumers
            )
            ready = torch.tensor([initialized], dtype=torch.int32)
            dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=process_group)
            self.active = bool(ready.item())

    def complete(self, consumers: Sequence[str]) -> None:
        self.completed.update(consumers)

    def reset(self, consumer: str = "rollout") -> None:
        self.completed.discard(consumer)
