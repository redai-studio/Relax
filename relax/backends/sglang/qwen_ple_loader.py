# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from collections.abc import Iterator

import torch
from safetensors import safe_open
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.model_loader.loader import DefaultModelLoader


class QwenNoPLELoader(DefaultModelLoader):
    """Skip PLE before materializing tensors, including in mixed HF shards."""

    def __init__(self, load_config: LoadConfig) -> None:
        load_config.load_format = LoadFormat.SAFETENSORS
        super().__init__(load_config)

    def _get_weights_iterator(self, source: DefaultModelLoader.Source) -> Iterator[tuple[str, torch.Tensor]]:
        _, files, _ = self._prepare_weights(
            source.model_or_path, source.revision, False, source.allow_patterns_overrides
        )
        for path in files:
            with safe_open(path, framework="pt", device="cpu") as shard:
                for name in shard.keys():
                    if ".ple." not in name:
                        yield source.prefix + name, shard.get_tensor(name)
