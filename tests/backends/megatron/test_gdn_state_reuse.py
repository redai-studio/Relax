# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from importlib import import_module
from unittest.mock import patch

import pytest
import torch


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="FLA state reuse requires CUDA"
)
def test_gdn_state_reuse_preserves_gradients(monkeypatch: pytest.MonkeyPatch) -> None:
    chunk = import_module("fla.ops.gated_delta_rule.chunk")
    q, k, v = [torch.randn(1, 192, 2, 64, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    g = -torch.rand(1, 192, 2, device="cuda")
    beta = torch.rand_like(g)
    inputs = tuple(x.requires_grad_() for x in (q, k, v, g, beta))
    grad = torch.randn_like(v)

    def run(reuse: bool):
        monkeypatch.setenv("RELAX_QWEN38_GDN_STATE_REUSE", str(int(reuse)))
        with patch.object(chunk, "recompute_w_u_fwd", wraps=chunk.recompute_w_u_fwd) as rebuild:
            out, _ = chunk.chunk_gated_delta_rule(*inputs, use_qk_l2norm_in_kernel=True)
            gradients = torch.autograd.grad(out, inputs, grad)
        assert rebuild.call_count == int(not reuse)
        return out, gradients

    reference = run(False)
    torch.testing.assert_close(run(True), reference)
