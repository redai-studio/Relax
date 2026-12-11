# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from typing import Any

from transfer_queue import SeqlenBalancedSampler
from transfer_queue.sampler.base import BaseSampler


class SFTTopologySampler(BaseSampler):
    """Reuse the balanced sampler at each requested SFT DP size."""

    def __init__(self, n_samples_per_prompt: int, dp_size: int) -> None:
        super().__init__()
        self.n_samples_per_prompt = n_samples_per_prompt
        self.dp_size = dp_size
        self.samplers: dict[int, SeqlenBalancedSampler] = {}

    def _sampler(self, task_name: str) -> SeqlenBalancedSampler:
        prefix, separator, dp = task_name.rpartition(":dp")
        size = int(dp) if separator and prefix.startswith("sft_train:executor") else self.dp_size
        if size not in self.samplers:
            self.samplers[size] = SeqlenBalancedSampler(self.n_samples_per_prompt, size)
        return self.samplers[size]

    def sample(
        self, ready_indexes: list[int], batch_size: int, task_name: str = "", partition_id: str = "", **kwargs: Any
    ) -> tuple[list[int], list[int]]:
        return self._sampler(task_name).sample(ready_indexes, batch_size, task_name, partition_id, **kwargs)

    def has_cached_result(
        self, partition_id: str, task_name: str, sampling_config: dict[str, Any] | None = None
    ) -> bool:
        return self._sampler(task_name).has_cached_result(partition_id, task_name, sampling_config)

    def clear_cache(self, partition_id: str) -> None:
        for sampler in self.samplers.values():
            sampler.clear_cache(partition_id)

    def save_checkpoint(self) -> dict:
        return {size: sampler.save_checkpoint() for size, sampler in self.samplers.items()}

    def load_checkpoint(self, state: dict) -> None:
        self.samplers.clear()
        for size, sampler_state in state.items():
            sampler = SeqlenBalancedSampler(self.n_samples_per_prompt, size)
            sampler.load_checkpoint(sampler_state)
            self.samplers[size] = sampler
