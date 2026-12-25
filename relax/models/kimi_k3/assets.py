# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Kimi K3/K3.1 model assets for Agentic dispatch."""

from relax.utils.data import kimi_k3


MODEL_TYPES = ("kimi_k3", "kimi_k31")
AGENTIC_CHAT_TEMPLATE = kimi_k3
AGENTIC_DEFAULT_CHAT_TEMPLATE_KWARGS = {"thinking": True}
AGENTIC_DEFAULT_REASONING_PARSER = "kimi_k3"
AGENTIC_DEFAULT_TOOL_CALL_PARSER = "kimi_k3"
