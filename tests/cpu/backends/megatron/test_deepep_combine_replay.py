# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from unittest.mock import Mock

import pytest
import torch


def test_combine_replay_keeps_current_dispatch_handle(monkeypatch: pytest.MonkeyPatch) -> None:
    from megatron.core.transformer.moe import fused_a2a

    from relax.models.qwen3_8.qsa_cp import _with_replay

    monkeypatch.setenv("RELAX_QWEN38_MOE_COMBINE_REPLAY", "1")
    transport = Mock()
    transport.combine.side_effect = lambda x, **kw: (x * 2, None, None)
    transport.dispatch.side_effect = lambda grad, **kw: (grad * 2, None, None, None, None, None)
    monkeypatch.setattr(fused_a2a, "get_buffer", lambda group, size: transport)

    @_with_replay
    def combine(x, handle):
        return fused_a2a.FusedCombine.apply(x, None, handle, False, False)[0]

    x = torch.randn(4, 8, requires_grad=True)
    with torch.no_grad():
        combine(x, object()).add_(1)
    fresh = object()
    output = combine(x, fresh)
    torch.testing.assert_close(output, 2 * x)
    output.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 2))
    transport.combine.assert_called_once()
    assert transport.dispatch.call_args.kwargs["handle"] is fresh
