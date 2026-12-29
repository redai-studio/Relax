# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""External HY4 Flash for SGLang v1.0.0.

SGLang v1.0.1 ships the model and processor. Before removing this package,
verify Shard P2P cache refresh under CUDA graphs and BF16 logprob parity.
See examples/models/hy4-flash-base/README.md for migration checks.
"""

from sglang.srt.hf_transformers.common import _CONFIG_REGISTRY, AutoConfig

from .config import HYV4FlashConfig, HYV4FlashTextConfig


# Override the lightweight training config only when loading this package.
for config in (HYV4FlashConfig, HYV4FlashTextConfig):
    AutoConfig.register(config.model_type, config, exist_ok=True)
    _CONFIG_REGISTRY[config.model_type] = config
