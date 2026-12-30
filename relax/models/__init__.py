# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from __future__ import annotations

import json
import os
import threading
from importlib import import_module
from typing import Any

from relax.utils.model_assets import checkpoint_base_requirements, get_model_assets


# Recognize saved model requirements even when a different provider is active.
CHECKPOINT_BASE_REQUIREMENTS = checkpoint_base_requirements()
_OMNI_NAMES = ("Qwen3OmniMoEBridge", "Qwen3OmniMoeModel", "Qwen3OmniModelProvider")
# Set when the Qwen3-Omni symbols could not be bound, so __getattr__ can name the
# real cause instead of a bare "cannot import name" far from it.
_OMNI_IMPORT_ERROR: Exception | None = None
_MINIMAX_IMPORT_ERROR: ImportError | None = None

_HF_CONFIGS_REGISTERED = False
_REGISTERED_BRIDGES: set[str] = set()
_ALL_BRIDGES_REGISTERED = False
_BRIDGE_LOCK = threading.Lock()


def _register_keye_vl2() -> None:
    try:
        from relax.models import keye_vl2  # noqa: F401
    except ImportError as _e:
        from relax.utils.logging_utils import get_logger

        get_logger(__name__).warning("Failed to import relax.models.keye_vl2: %s", _e)


def _register_qwen_omni() -> None:
    global _OMNI_IMPORT_ERROR
    try:
        from megatron.bridge.models.qwen_omni import (  # type: ignore[attr-defined]
            Qwen3OmniModelProvider,
            Qwen3OmniMoEBridge,
            Qwen3OmniMoeModel,
        )

        globals()["Qwen3OmniModelProvider"] = Qwen3OmniModelProvider
        globals()["Qwen3OmniMoEBridge"] = Qwen3OmniMoEBridge
        globals()["Qwen3OmniMoeModel"] = Qwen3OmniMoeModel
    except (ImportError, AttributeError):
        # Keep optional Omni import failures from disabling unrelated model paths.
        try:
            from relax.models.qwen_omni.modeling_qwen3_omni.model import Qwen3OmniMoeModel
            from relax.models.qwen_omni.qwen3_omni_bridge import Qwen3OmniMoEBridge
            from relax.models.qwen_omni.qwen3_omni_provider import Qwen3OmniModelProvider

            globals()["Qwen3OmniModelProvider"] = Qwen3OmniModelProvider
            globals()["Qwen3OmniMoEBridge"] = Qwen3OmniMoEBridge
            globals()["Qwen3OmniMoeModel"] = Qwen3OmniMoeModel
        except Exception as _e:
            from relax.utils.logging_utils import get_logger

            _OMNI_IMPORT_ERROR = _e
            get_logger(__name__).warning("Failed to import relax.models.qwen_omni (Omni path disabled): %s", _e)


def _register_glm_moe_dsa() -> None:
    try:
        from relax.models import glm_moe_dsa  # noqa: F401
    except Exception as _e:
        from relax.utils.logging_utils import get_logger

        get_logger(__name__).warning("Failed to import relax.models.glm_moe_dsa: %s", _e)


def _register_dots_ocr() -> None:
    try:
        from relax.models.dots_ocr import megatron as dots_ocr_megatron  # noqa: F401
    except Exception as _e:
        import logging as _logging

        _logging.getLogger(__name__).warning("Failed to import relax.models.dots_ocr.megatron: %s", _e)


def _register_gemma4() -> None:
    try:
        from relax.models.gemma4 import Gemma4DenseBridge as _Gemma4DenseBridge  # noqa: F401
    except Exception as _e:
        import logging as _logging

        _logging.getLogger(__name__).warning("Failed to import relax.models.gemma4: %s", _e)


def _register_kimi_k3() -> None:
    try:
        from relax.models import kimi_k3  # noqa: F401
    except Exception as _e:
        from relax.utils.logging_utils import get_logger

        get_logger(__name__).warning("Failed to import relax.models.kimi_k3: %s", _e)


def _register_minimax_m31() -> None:
    global _MINIMAX_IMPORT_ERROR
    try:
        from relax.models import minimax_m31  # noqa: F401
    except ImportError as _e:
        from relax.utils.logging_utils import get_logger

        _MINIMAX_IMPORT_ERROR = _e
        get_logger(__name__).warning("Failed to import relax.models.minimax_m31: %s", _e)


def _register_mimo_v2() -> None:
    try:
        from relax.models import mimo_v2  # noqa: F401
    except ImportError as _e:
        from relax.utils.logging_utils import get_logger

        get_logger(__name__).warning("Failed to import relax.models.mimo_v2: %s", _e)


def _register_hy_v4_flash() -> None:
    try:
        from relax.models.hy_v4_flash.configuration import register_hy4

        register_hy4()
        import_module("relax.models.hy_v4_flash.bridge")
    except ImportError as _e:
        from relax.utils.logging_utils import get_logger

        get_logger(__name__).debug("Hy4 Megatron bridge unavailable: %s", _e)


def _register_deepseekv41() -> None:
    try:
        from relax.models.deepseekv41 import register_hf_config

        register_hf_config()
        from relax.models.deepseekv41 import DeepSeekV41Bridge  # noqa: F401
    except Exception as _e:
        from relax.utils.logging_utils import get_logger

        get_logger(__name__).warning("Failed to import relax.models.deepseekv41: %s", _e)


def _register_muse_glimmer() -> None:
    try:
        import_module("relax.models.muse_glimmer.bridge")
    except ImportError as _e:
        from relax.utils.logging_utils import get_logger

        get_logger(__name__).debug("Muse Glimmer Megatron bridge unavailable: %s", _e)


def _register_qwen4() -> None:
    try:
        from relax.models.qwen4 import bridge as qwen4_bridge  # noqa: F401
    except ImportError as _e:
        from relax.utils.logging_utils import get_logger

        get_logger(__name__).debug("Qwen4 Megatron bridge unavailable: %s", _e)


_BRIDGE_REGISTRARS = {
    "keye_vl2": _register_keye_vl2,
    "qwen_omni": _register_qwen_omni,
    "glm_moe_dsa": _register_glm_moe_dsa,
    "dots_ocr": _register_dots_ocr,
    "gemma4": _register_gemma4,
    "kimi_k3": _register_kimi_k3,
    "minimax_m31": _register_minimax_m31,
    "mimo_v2": _register_mimo_v2,
    "hy_v4_flash": _register_hy_v4_flash,
    "deepseekv41": _register_deepseekv41,
    "muse_glimmer": _register_muse_glimmer,
    "qwen4": _register_qwen4,
}

_MODEL_TYPE_TO_BRIDGE_KEY = {
    "KeyeVL2": "keye_vl2",
    "keye_vl2": "keye_vl2",
    "qwen3_omni": "qwen_omni",
    "qwen3_omni_moe": "qwen_omni",
    "qwen2_5_omni": "qwen_omni",
    "glm_moe_dsa": "glm_moe_dsa",
    "glm5": "glm_moe_dsa",
    "dots_ocr": "dots_ocr",
    "dots_vit": "dots_ocr",
    "gemma4": "gemma4",
    "gemma4_vl": "gemma4",
    "gemma4_text": "gemma4",
    "kimi_k3": "kimi_k3",
    "kimi_k31": "kimi_k3",
    "minimax_m3_vl": "minimax_m31",
    "minimax_m3": "minimax_m31",
    "mimo_v2": "mimo_v2",
    "mimo_v2_flash": "mimo_v2",
    "hy_v4_flash": "hy_v4_flash",
    "deepseek_v41": "deepseekv41",
    "muse_glimmer": "muse_glimmer",
    "qwen4": "qwen4",
    "qwen4_moe": "qwen4",
    "qwen4_moe_text": "qwen4",
    "qwen4_moe_vision": "qwen4",
}


def register_hf_configs() -> None:
    """Register custom local HuggingFace AutoConfigs without importing Megatron."""
    global _HF_CONFIGS_REGISTERED
    if _HF_CONFIGS_REGISTERED:
        return
    with _BRIDGE_LOCK:
        if _HF_CONFIGS_REGISTERED:
            return
        try:
            from relax.models.hy_v4_flash.configuration import register_hy4

            register_hy4()
        except ImportError as _e:
            from relax.utils.logging_utils import get_logger

            get_logger(__name__).debug("Hy4 HF config unavailable: %s", _e)
        try:
            from relax.models.deepseekv41.configuration import register_hf_config

            register_hf_config()
        except Exception as _e:
            from relax.utils.logging_utils import get_logger

            get_logger(__name__).warning("Failed to register deepseekv41 HF config: %s", _e)
        _HF_CONFIGS_REGISTERED = True


def register_megatron_bridges(model_type: str | None = None) -> None:
    """Lazily register Relax custom Megatron bridges.

    When *model_type* is given, only the matching custom bridge (if any) is
    imported. Standard upstream models (e.g. ``qwen3``, ``qwen2``, ``llama``)
    incur zero extra imports. Passing ``model_type=None`` registers all custom
    bridges for backward compatibility.
    """
    global _ALL_BRIDGES_REGISTERED
    if model_type is not None:
        key = _MODEL_TYPE_TO_BRIDGE_KEY.get(model_type)
        if key is None or key in _REGISTERED_BRIDGES:
            return
        with _BRIDGE_LOCK:
            if key not in _REGISTERED_BRIDGES:
                _BRIDGE_REGISTRARS[key]()
                _REGISTERED_BRIDGES.add(key)
        return

    if _ALL_BRIDGES_REGISTERED:
        return
    with _BRIDGE_LOCK:
        if _ALL_BRIDGES_REGISTERED:
            return
        for key, fn in _BRIDGE_REGISTRARS.items():
            if key not in _REGISTERED_BRIDGES:
                fn()
                _REGISTERED_BRIDGES.add(key)
        _ALL_BRIDGES_REGISTERED = True


def _read_checkpoint_model_type(checkpoint: str | os.PathLike[str] | None) -> str | None:
    if not checkpoint:
        return None
    config_path = os.path.join(os.fspath(checkpoint), "config.json")
    try:
        with open(config_path, encoding="utf-8") as f:
            data = json.load(f)
        model_type = data.get("model_type")
        return model_type if isinstance(model_type, str) else None
    except OSError:
        return None
    except Exception:
        return None


def ensure_megatron_bridge_for_checkpoint(checkpoint: str | os.PathLike[str] | None) -> str | None:
    """Ensure any Relax-owned Megatron bridge for *checkpoint* is registered."""
    model_type = _read_checkpoint_model_type(checkpoint)
    register_megatron_bridges(model_type)
    try:
        from relax.backends.megatron import ensure_qwen_vl_rotary_patches

        ensure_qwen_vl_rotary_patches(model_type)
    except Exception:
        pass
    return model_type


__all__ = [
    "CHECKPOINT_BASE_REQUIREMENTS",
    "ensure_megatron_bridge_for_checkpoint",
    "load_training_hf_config",
    "register_hf_configs",
    "register_megatron_bridges",
]


def load_training_hf_config(checkpoint: str) -> Any:
    """Use the model's training configuration when it differs from the
    inference registration."""
    register_hf_configs()
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
    module = getattr(get_model_assets(config.model_type), "TRAINING_CONFIG_MODULE", None)
    return import_module(module).training_hf_config(checkpoint, config) if module else config


def __getattr__(name: str):
    """Lazily resolve Omni symbols or explain why they could not be imported."""
    if name in _OMNI_NAMES:
        register_megatron_bridges("qwen3_omni_moe")
        if name in globals():
            return globals()[name]
        raise ImportError(
            f"relax.models.{name} is unavailable because the Qwen3-Omni model path failed to "
            f"import: {_OMNI_IMPORT_ERROR!r}. Fix that import (it is usually a torch/torchao or "
            "megatron.bridge version skew) or use a model that does not need Qwen3-Omni."
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
