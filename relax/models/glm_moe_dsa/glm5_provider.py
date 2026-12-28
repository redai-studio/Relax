"""GLM5 uses MLAModelProvider directly.

This module is kept for import compatibility.
"""

from megatron.bridge.models.mla_provider import MLAModelProvider as GLM5ModelProvider


__all__ = ["GLM5ModelProvider"]
