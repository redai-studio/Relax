# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""The fused linear CE entrypoint keeps its architecture dispatch across import
orders."""

import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("backport_first", [False, True], ids=["wrapper-first", "backport-first"])
def test_ce_dispatch_preserves_entrypoint_identity(backport_first: bool) -> None:
    # Each import order needs a fresh interpreter. Only the hardware and the
    # leaf GPU kernels are replaced; import and architecture dispatch are real.
    script = """
import importlib
import sys
from types import SimpleNamespace
import torch

kernel_module = "relax.backends.megatron.kernels.linear_cross_entropy"
if sys.argv[1] == "True":
    importlib.import_module(kernel_module)
else:
    # Model a CuTe installation that lacks the Blackwell-specific helpers.
    sys.modules["cutlass.utils.blackwell_helpers"] = None

from relax.backends.megatron import fused_linear_ce
original = fused_linear_ce.linear_cross_entropy
backport_result, hopper_result = object(), object()
fused_linear_ce._LinearCE.apply = lambda *args: hopper_result
hidden = SimpleNamespace(is_cuda=True, device=torch.device("cuda:0"), numel=lambda: 1)
torch.cuda.get_device_capability = lambda *_: (9, 0)
assert original(hidden, hidden, hidden, None) is hopper_result

kernel = importlib.import_module(kernel_module)
kernel.linear_cross_entropy = lambda *args, **kwargs: backport_result
torch.cuda.get_device_capability = lambda *_: (10, 0)
assert fused_linear_ce.linear_cross_entropy(hidden, hidden, hidden, None) is backport_result
assert fused_linear_ce.linear_cross_entropy is original
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(backport_first)],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
