# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from importlib import import_module
from typing import Any

from relax.utils.model_assets import checkpoint_base_requirements, get_model_assets


# Recognize saved model requirements even when a different provider is active.
CHECKPOINT_BASE_REQUIREMENTS = checkpoint_base_requirements()
_OMNI_NAMES = ("Qwen3OmniMoEBridge", "Qwen3OmniMoeModel", "Qwen3OmniModelProvider")
# Set when the Qwen3-Omni symbols could not be bound, so __getattr__ can name the
# real cause instead of a bare "cannot import name" far from it.
_OMNI_IMPORT_ERROR: Exception | None = None

try:
    from relax.models import keye_vl2  # noqa: F401
except ImportError as _e:
    from relax.utils.logging_utils import get_logger

    get_logger(__name__).warning("Failed to import relax.models.keye_vl2: %s", _e)

try:
    from megatron.bridge.models.qwen_omni import (  # type: ignore[attr-defined]
        Qwen3OmniModelProvider,
        Qwen3OmniMoEBridge,
        Qwen3OmniMoeModel,
    )
except (ImportError, AttributeError):
    # Keep optional Omni import failures from disabling unrelated model paths.
    try:
        from relax.models.qwen_omni.modeling_qwen3_omni.model import Qwen3OmniMoeModel  # noqa: F401
        from relax.models.qwen_omni.qwen3_omni_bridge import Qwen3OmniMoEBridge  # noqa: F401
        from relax.models.qwen_omni.qwen3_omni_provider import Qwen3OmniModelProvider  # noqa: F401
    except Exception as _e:
        from relax.utils.logging_utils import get_logger

        _OMNI_IMPORT_ERROR = _e
        get_logger(__name__).warning("Failed to import relax.models.qwen_omni (Omni path disabled): %s", _e)

# Own try/except so a failure above still lets @register_bridge run -- otherwise
# AutoBridge silently falls back to the generic MLA bridge.
try:
    from relax.models import glm_moe_dsa  # noqa: F401
except Exception as _e:
    from relax.utils.logging_utils import get_logger

    get_logger(__name__).warning("Failed to import relax.models.glm_moe_dsa: %s", _e)

try:
    from relax.models.glm_loop.bridge import GlmLoopBridge as GlmLoopBridge
    from relax.models.glm_loop.config import GlmLoopConfig as GlmLoopConfig
except ImportError as _e:
    from relax.utils.logging_utils import get_logger

    get_logger(__name__).debug("GLM-5.4 Bridge unavailable: %s", _e)

# Register DotsOCR2 bridge. Importing the module triggers its
# @MegatronModelBridge.register_bridge decorator.
try:
    from relax.models.dots_ocr import megatron as dots_ocr_megatron  # noqa: F401
except Exception as _e:
    import logging as _logging

    _logging.getLogger(__name__).warning("Failed to import relax.models.dots_ocr.megatron: %s", _e)


# Register the gemma-4 bridge, overriding upstream's entry so gemma-4 builds
# with Relax's packed-safe core attention.
try:
    from relax.models.gemma4 import Gemma4DenseBridge as _Gemma4DenseBridge  # noqa: F401
except Exception as _e:
    import logging as _logging

    _logging.getLogger(__name__).warning("Failed to import relax.models.gemma4: %s", _e)


# Register the complete K3 VL model in place of upstream's language-only bridge.
try:
    from relax.models import kimi_k3  # noqa: F401
except Exception as _e:
    from relax.utils.logging_utils import get_logger

    get_logger(__name__).warning("Failed to import relax.models.kimi_k3: %s", _e)


_MINIMAX_IMPORT_ERROR: ImportError | None = None
try:
    from relax.models import minimax_m31  # noqa: F401
except ImportError as _e:
    from relax.utils.logging_utils import get_logger

    _MINIMAX_IMPORT_ERROR = _e
    get_logger(__name__).warning("Failed to import relax.models.minimax_m31: %s", _e)


try:
    from relax.models import mimo_v2  # noqa: F401
except ImportError as _e:
    from relax.utils.logging_utils import get_logger

    get_logger(__name__).warning("Failed to import relax.models.mimo_v2: %s", _e)


try:
    from relax.models.hy_v4_flash.configuration import register_hy4

    register_hy4()
    import_module("relax.models.hy_v4_flash.bridge")
except ImportError as _e:
    from relax.utils.logging_utils import get_logger

    get_logger(__name__).debug("Hy4 Megatron bridge unavailable: %s", _e)


# Register V4.1's configuration and text-weight conversion before AutoBridge dispatch.
try:
    from relax.models.deepseekv41 import register_hf_config

    register_hf_config()
    from relax.models.deepseekv41 import DeepSeekV41Bridge  # noqa: F401
except Exception as _e:
    from relax.utils.logging_utils import get_logger

    get_logger(__name__).warning("Failed to import relax.models.deepseekv41: %s", _e)


try:
    from relax.models.muse_glimmer import bridge as muse_glimmer_bridge  # noqa: F401
except ImportError as _e:
    from relax.utils.logging_utils import get_logger

    get_logger(__name__).debug("Muse Glimmer Megatron bridge unavailable: %s", _e)


try:
    from relax.models.qwen4 import bridge as qwen4_bridge  # noqa: F401
except ImportError as _e:
    from relax.utils.logging_utils import get_logger

    get_logger(__name__).debug("Qwen4 Megatron bridge unavailable: %s", _e)


# Only advertise what actually got bound: exporting an unbound name here makes
# `from relax.models import *` die with an unrelated AttributeError.
__all__ = [_name for _name in _OMNI_NAMES if _name in globals()]


def load_training_hf_config(checkpoint: str) -> Any:
    """Use the model's training configuration when it differs from the
    inference registration."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
    module = getattr(get_model_assets(config.model_type), "TRAINING_CONFIG_MODULE", None)
    return import_module(module).training_hf_config(checkpoint, config) if module else config


def __getattr__(name: str):
    """Explain a missing Omni symbol instead of raising far from the cause."""
    if name in _OMNI_NAMES:
        raise ImportError(
            f"relax.models.{name} is unavailable because the Qwen3-Omni model path failed to "
            f"import: {_OMNI_IMPORT_ERROR!r}. Fix that import (it is usually a torch/torchao or "
            "megatron.bridge version skew) or use a model that does not need Qwen3-Omni."
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
