# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import ctypes
import os
from contextlib import AbstractContextManager, nullcontext


def unmanaged_tms_allocations() -> AbstractContextManager:
    """Keep communication allocations outside an active TMS region."""
    if "torch_memory_saver" in os.environ.get("LD_PRELOAD", ""):
        active = ctypes.CDLL(None).tms_get_interesting_region
        active.restype = ctypes.c_bool
        if active():
            from torch_memory_saver import torch_memory_saver

            return torch_memory_saver.disable()
    return nullcontext()
