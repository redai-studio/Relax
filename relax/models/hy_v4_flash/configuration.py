# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Load the composite base checkpoint even when Transformers has no Hy4
registration."""

from typing import Any

from transformers import AutoConfig, PretrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING


class Hy4Config(PretrainedConfig):
    model_type = "hy_v4_flash"
    sub_configs = {"text_config": PretrainedConfig, "vision_config": PretrainedConfig}

    def __init__(self, text_config: dict | None = None, vision_config: dict | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.text_config = PretrainedConfig(**(text_config or {}))
        self.vision_config = PretrainedConfig(**(vision_config or {}))


def register_hy4() -> None:
    if "hy_v4_flash" not in CONFIG_MAPPING:
        AutoConfig.register(Hy4Config.model_type, Hy4Config, exist_ok=True)
