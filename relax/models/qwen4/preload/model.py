# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Preload the frozen host PLE table for online Qwen4 weight updates."""

import json
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import torch
from safetensors import safe_open
from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration as BaseQwen4
from sglang.srt.runtime_context import get_model

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def ple_shards(root: Path) -> Iterator[tuple[str, torch.Tensor]]:
    index = json.loads((root / "model.safetensors.index.json").read_text())
    files = defaultdict(list)
    for name, filename in index["weight_map"].items():
        if ".ple.ple_embedding.ngram_embedding.shard_" in name:
            files[filename].append(name)
    if not files:
        raise ValueError("Missing Qwen4 n-gram table")
    for filename, names in files.items():
        with safe_open(root / filename, framework="pt", device="cpu") as shard:
            for name in names:
                yield name, shard.get_tensor(name)


class Qwen4ExpForConditionalGeneration(BaseQwen4):
    _ple_loaded = False

    def post_load_weights(self) -> None:
        super().post_load_weights()
        if self._ple_loaded:
            return
        config = get_model()
        if config.load_format != "dummy":
            raise ValueError("Qwen4 PLE preloading requires dummy initialization")
        fp8 = config.quantization == "fp8"
        for name, parameter in self.named_parameters():
            if parameter.dtype == torch.float8_e4m3fn and (not fp8 or ".mlp.experts." not in name):
                raise ValueError(f"Unexpected FP8 parameter outside routed experts: {name}")
        super().load_weights(ple_shards(Path(config.model_path)))
        self._ple_loaded = True
        logger.info("Loaded frozen Qwen4 PLE shards directly from HF")


EntryClass = Qwen4ExpForConditionalGeneration
