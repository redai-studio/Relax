# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check native PLE fallback decisions without running the fused convolution."""

from types import SimpleNamespace

import pytest
import torch

from relax.models.qwen3_8.ops import ple_fused_conv


@pytest.mark.parametrize("mode", ["cpu", "cp", "streamed"])
def test_ple_fused_conv_preserves_native_fallback(monkeypatch, mode):
    from megatron.core import parallel_state

    monkeypatch.setenv("RELAX_QWEN38_PLE_STREAMED", "1" if mode == "streamed" else "0")
    monkeypatch.setattr(parallel_state, "get_context_parallel_world_size", lambda: 2 if mode == "cp" else 1)
    # Keep the other eligibility checks satisfied so each mode tests its own rejection.
    if mode == "cpu":
        hidden = torch.ones(3, 1, 20, dtype=torch.bfloat16)
    else:
        hidden = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16)
    assert not ple_fused_conv.supported(SimpleNamespace(), hidden)
