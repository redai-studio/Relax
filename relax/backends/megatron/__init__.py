# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import importlib
import logging

from relax.utils.env import Envs

from .compat import load_megatron_adaptor


try:
    # torch_npu aliases torch.cuda onto the NPU, so after the Megatron adaptor
    # is imported triton 3.6 reports both its CUDA and Ascend drivers as active
    # and `driver.active` raises instead of picking one. Pin Ascend first --
    # fla caches the backend it sees at import time, and the adaptor imports it.
    import torch_npu  # noqa: F401
    import triton
    from triton.backends.ascend.driver import NPUDriver

    triton.runtime.driver.set_active(NPUDriver())
except ImportError:
    pass

# Install NPU stand-ins before a config Namespace is unpickled.
legacy_repatch = load_megatron_adaptor()

# Custom Relax bridges are registered lazily via relax.models.ensure_megatron_bridge_for_checkpoint().

# Extension hook (analogue of ``--custom-generate-function-path``): every
# Megatron actor / driver loads this module, so any module names listed in
# ``RELAX_EXTRA_MODULES`` (comma-separated) are imported here for their
# side effects — typically downstream packages registering Megatron-Bridge
# converters, model providers, or family-token tables.
for _mod in filter(None, (m.strip() for m in Envs.RELAX_EXTRA_MODULES.split(","))):
    try:
        importlib.import_module(_mod)
    except BaseException as e:
        print(f"failed to import RELAX_EXTRA_MODULES entry {_mod!r}, error={e}")

from relax.utils.device import device_module  # noqa: E402


try:
    try:
        import _relax_hybrid_ep as deep_ep
    except ImportError:
        import deep_ep
    from torch_memory_saver import torch_memory_saver

    old_init = deep_ep.Buffer.__init__

    def new_init(self, *args, **kwargs):
        if torch_memory_saver._impl is not None:
            torch_memory_saver._impl._binary_wrapper.cdll.tms_set_interesting_region(False)
        old_init(self, *args, **kwargs)
        device_module.synchronize()
        if torch_memory_saver._impl is not None:
            torch_memory_saver._impl._binary_wrapper.cdll.tms_set_interesting_region(True)

    deep_ep.Buffer.__init__ = new_init
except ImportError:
    logging.warning("deep_ep is not installed, some functionalities may be limited.")


def patch_rotary_embedding(cls):
    _original_forward = cls.forward

    def _patched_forward(self, *args, packed_seq_params=None, **kwargs):
        return _original_forward(self, *args, **kwargs)

    cls.forward = _patched_forward


_QWEN_VL_ROTARY_PATCHED = False
_QWEN_OMNI_ROTARY_PATCHED = False


def ensure_qwen_vl_rotary_patches(model_type: str | None = None) -> None:
    """Lazily patch Qwen3-VL / Qwen3-Omni rotary embeddings only when needed."""
    global _QWEN_VL_ROTARY_PATCHED, _QWEN_OMNI_ROTARY_PATCHED
    need_vl = model_type is None or "vl" in model_type
    need_omni = model_type is None or "omni" in model_type
    if need_vl and not _QWEN_VL_ROTARY_PATCHED:
        _QWEN_VL_ROTARY_PATCHED = True
        try:
            from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.text_model import (
                Qwen3VLMoETextRotaryEmbedding,
                Qwen3VLTextRotaryEmbedding,
            )

            patch_rotary_embedding(Qwen3VLTextRotaryEmbedding)
            patch_rotary_embedding(Qwen3VLMoETextRotaryEmbedding)
        except ImportError:
            pass
    if need_omni and not _QWEN_OMNI_ROTARY_PATCHED:
        _QWEN_OMNI_ROTARY_PATCHED = True
        try:
            from megatron.bridge.models.qwen_omni.modelling_qwen3_omni.text_model import (
                Qwen3OmniMoeThinkerTextRotaryEmbedding,
            )

            patch_rotary_embedding(Qwen3OmniMoeThinkerTextRotaryEmbedding)
        except ImportError:
            pass


logging.getLogger("megatron").setLevel(logging.WARNING)
