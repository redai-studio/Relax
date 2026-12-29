# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from typing import Any

from transfer_queue import SeqlenBalancedSampler
from transfer_queue.sampler.base import BaseSampler

from relax.utils.data.sft_dp_balance import LptSampler


class SFTTopologySampler(BaseSampler):
    """Keep sampler caches separate across SFT layouts and packing budgets."""

    def __init__(self, n_samples_per_prompt: int, dp_size: int, *, lpt: dict | None = None) -> None:
        super().__init__()
        self.n_samples_per_prompt = n_samples_per_prompt
        self.dp_size = dp_size
        self.lpt = lpt
        self.samplers: dict[int | tuple, SeqlenBalancedSampler] = {}

    def _sampler(self, task_name: str, config: dict) -> SeqlenBalancedSampler:
        prefix, separator, dp = task_name.rpartition(":dp")
        size = int(dp) if separator and prefix.startswith("sft_train:executor") else self.dp_size
        options = config.get("sft_lpt", self.lpt)
        key = size if options is None else (size, tuple(sorted(options.items())))
        return self._get_or_create(key)

    def _get_or_create(self, key: int | tuple) -> SeqlenBalancedSampler:
        if key not in self.samplers:
            if isinstance(key, int):
                self.samplers[key] = SeqlenBalancedSampler(self.n_samples_per_prompt, key)
            else:
                size, options = key
                self.samplers[key] = LptSampler(size, **dict(options))
        return self.samplers[key]

    def sample(
        self, ready_indexes: list[int], batch_size: int, task_name: str = "", partition_id: str = "", **kwargs: Any
    ) -> tuple[list[int], list[int]]:
        sampler = self._sampler(task_name, kwargs)
        kwargs.pop("sft_lpt", None)
        return sampler.sample(ready_indexes, batch_size, task_name, partition_id, **kwargs)

    def has_cached_result(
        self, partition_id: str, task_name: str, sampling_config: dict[str, Any] | None = None
    ) -> bool:
        sampler = self._sampler(task_name, sampling_config or {})
        return sampler.has_cached_result(partition_id, task_name, sampling_config)

    def clear_cache(self, partition_id: str) -> None:
        for sampler in self.samplers.values():
            sampler.clear_cache(partition_id)

    def save_checkpoint(self) -> dict:
        return {size: sampler.save_checkpoint() for size, sampler in self.samplers.items()}

    def load_checkpoint(self, state: dict) -> None:
        self.samplers.clear()
        for key, sampler_state in state.items():
            self._get_or_create(key).load_checkpoint(sampler_state)
