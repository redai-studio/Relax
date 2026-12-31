# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Store one unsharded MLA row per pass within SGLang's KV allocation lifecycle."""

from collections.abc import Callable
from copy import copy
from functools import cache, partial
from typing import Any

import torch
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.memory_pool import KvBufferDesc, MHATokenToKVPool
from sglang.srt.plugins.hook_registry import HookRegistry, HookType

from relax.models.glm_loop.config import GlmLoopTextConfig


def _layout(config: GlmLoopTextConfig) -> list[tuple[int, int]]:
    width = config.kv_lora_rank + config.qk_rope_head_dim
    start = config.loop_prelude_layers
    return [
        (
            width + (config.index_head_dim if kind == "full" else 0),
            width if start <= i < start + config.loop_layers else 0,
        )
        for i, kind in enumerate(config.indexer_types)
    ]


class LoopKVPool(MHATokenToKVPool):
    def __init__(self, size: int, *, config: GlmLoopTextConfig, **kwargs: Any) -> None:
        self.layout = _layout(config)
        width = config.kv_lora_rank + config.qk_rope_head_dim
        kwargs.update(head_num=1, head_dim=width + config.index_head_dim, v_head_dim=width)
        super().__init__(size, **kwargs)

    def _create_buffers_normal(self) -> None:
        slots = self.size + self.page_size
        with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            self.k_buffer = [
                torch.zeros((slots, 1, k), device=self.device, dtype=self.store_dtype) for k, _ in self.layout
            ]
            # The backend reads the last dimension even on layers that never run twice.
            self.v_buffer = [
                torch.zeros((slots, int(v > 0), self.v_head_dim), device=self.device, dtype=self.store_dtype)
                for _, v in self.layout
            ]

    def _build_kv_buffer_descs(self) -> list[KvBufferDesc]:
        return [
            KvBufferDesc(f"{name}{i}", buf.shape, row_bytes=buf[0].nbytes, tokens_per_row=1)
            for name, buffers in (("k", self.k_buffer), ("v", self.v_buffer))
            for i, buf in enumerate(buffers)
        ]


def _cell_size(original: Callable, pool: Any, kvc: Any, num_layers: int) -> int:
    if kvc.model_config.hf_config.model_type != "glm_loop":
        return original(pool, kvc, num_layers)
    layout = _layout(kvc.model_config.hf_text_config)
    return sum(k + v for k, v in layout) * kvc.kv_cache_dtype.itemsize


def _build_pool(original: Callable, kvc: Any, **kwargs: Any) -> MHATokenToKVPool:
    if kvc.model_config.hf_config.model_type == "glm_loop":
        kwargs["mha_pool_class"] = partial(LoopKVPool, config=kvc.model_config.hf_text_config)
    return original(kvc, **kwargs)


def _init_capture(original: Callable, capturer: Any, model_config: Any, *args: Any, **kwargs: Any) -> None:
    if model_config.hf_config.model_type == "glm_loop":
        # Widen just the expert trace, leaving SGLang's model and KV layer counts intact.
        model_config = copy(model_config)
        text = model_config.hf_text_config = copy(model_config.hf_text_config)
        text.num_hidden_layers += text.loop_layers
        # SGLang 1.0 slices the trace by stage even for PP=1.
        if "stage_end_layer" in kwargs:
            kwargs["stage_end_layer"] = text.num_hidden_layers
    original(capturer, model_config, *args, **kwargs)


@cache
def register_loop_pool() -> None:
    # SGLang 0.5.21 sizes and constructs the MHA pool separately, both based on sharded heads.
    HookRegistry.register(
        "sglang.srt.model_executor.pool_configurator.DefaultPoolConfigurator._compute_cell_size",
        _cell_size,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.mem_cache.kv_cache_configurator.KVCacheConfigurator._build_mha_kv_pool",
        _build_pool,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.state_capturer.routed_experts.RoutedExpertsCapturer.__init__",
        _init_capture,
        HookType.AROUND,
    )
    HookRegistry.apply_hooks()
