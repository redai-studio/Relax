# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import importlib
import logging

from relax.utils.env import Envs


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

try:
    # Installs the NPU stand-ins; must run before a config Namespace is unpickled.
    import megatron_adaptor  # noqa
except ImportError:
    pass

try:
    import relax.models  # noqa
except BaseException as e:
    print(f"failed to import relax.models, error={e}")

CHUNKED_MTP_INSTALL_ERROR: BaseException | None = None

try:
    # core_v0.18 does not carry the 920 Megatron patch that dispatches
    # process_mtp_loss into Relax's chunked implementation.  Install the same
    # dispatch from the Relax side so Megatron-LM stays at the four required
    # release patches.
    from relax.models.common.chunked_mtp_loss import install_chunked_mtp_loss_patch

    install_chunked_mtp_loss_patch()
except BaseException as e:
    CHUNKED_MTP_INSTALL_ERROR = e
    print(f"failed to install chunked MTP loss dispatch, error={e}")


def require_chunked_mtp_dispatch() -> None:
    """Fail fast when a chunked-MTP run did not install its dispatch.

    The MTP head-call accounting in ``forward_step`` assumes the class-level
    ``process_mtp_loss`` is Relax's chunked implementation.  Falling back to
    the original implementation would let it consume the deferred main head as
    an MTP head, producing wrong losses instead of a clear error.
    """
    from megatron.core.models.gpt import gpt_model

    if getattr(gpt_model.process_mtp_loss, "_relax_chunked_mtp", False):
        return
    message = "Chunked MTP loss is enabled but its dispatch was not installed"
    if CHUNKED_MTP_INSTALL_ERROR is not None:
        raise RuntimeError(message) from CHUNKED_MTP_INSTALL_ERROR
    raise RuntimeError(message)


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

from relax.utils.device import device_module  # noqa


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


try:
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.text_model import (
        Qwen3VLMoETextRotaryEmbedding,
        Qwen3VLTextRotaryEmbedding,
    )

    patch_rotary_embedding(Qwen3VLTextRotaryEmbedding)
    patch_rotary_embedding(Qwen3VLMoETextRotaryEmbedding)
except ImportError:
    pass

try:
    from megatron.bridge.models.qwen_omni.modelling_qwen3_omni.text_model import Qwen3OmniMoeThinkerTextRotaryEmbedding

    patch_rotary_embedding(Qwen3OmniMoeThinkerTextRotaryEmbedding)
except ImportError:
    pass

logging.getLogger("megatron").setLevel(logging.WARNING)
