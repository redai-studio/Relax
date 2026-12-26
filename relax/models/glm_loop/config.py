# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""HF configuration support for GLM-5.4 on the GLM-5.3 training image."""

from transformers import AutoConfig, PretrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig, Glm5NextVisionConfig


class GlmLoopTextConfig(PretrainedConfig):
    model_type = "glm_loop_text"


class GlmLoopConfig(Glm5NextConfig):
    model_type = "glm_loop"
    sub_configs_defaults = {"text_config": GlmLoopTextConfig, "vision_config": Glm5NextVisionConfig}


if GlmLoopConfig.model_type not in CONFIG_MAPPING:
    AutoConfig.register(GlmLoopConfig.model_type, GlmLoopConfig)
