# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""GLM-5.3-Flash model assets for Agentic and SGLang dispatch."""

from relax.utils.data import glm53


MODEL_TYPES = ("glm5_next",)
AGENTIC_CHAT_TEMPLATE = glm53
SGLANG_LAUNCH_ADAPTER = "relax.backends.sglang.glm53_flash.launch"
AGENTIC_DEFAULT_CHAT_TEMPLATE_KWARGS = {"reasoning_effort": "low"}
AGENTIC_DEFAULT_REASONING_PARSER = "glm45"
AGENTIC_DEFAULT_TOOL_CALL_PARSER = "glm47"
