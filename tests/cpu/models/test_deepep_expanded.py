# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from relax.models.common.deepep_expanded import ExpandedDispatch


@pytest.mark.parametrize("cache", [None, False, True])
def test_expanded_dispatch_replay_and_reverse_collective(cache):
    buffer = Mock()
    x = torch.randn(3, 4, dtype=torch.bfloat16, requires_grad=True)
    probs = torch.randn(3, 2, requires_grad=True)
    ids = torch.tensor([[0, 1], [1, 2], [2, 0]])
    handle = SimpleNamespace(topk_idx=ids, num_sms=8)
    event = Mock()
    buffer.dispatch.return_value = (
        x.detach().repeat_interleave(2, dim=0),
        None,
        probs.detach().flatten(),
        handle,
        event,
    )
    buffer.combine.return_value = (torch.ones_like(x), torch.ones_like(probs), event)
    replay = None if cache is None else {"cache_dispatch": cache}
    options = (128, True, True) if replay is None else None

    def dispatch():
        return ExpandedDispatch.apply(buffer, x, ids, probs, 3, 8, replay, options)

    if replay is not None:
        with torch.no_grad():
            dispatch()
    out, weights, actual_handle = dispatch()
    assert actual_handle is handle
    (out.sum() + weights.sum()).backward()
    assert torch.equal(x.grad, torch.ones_like(x))
    assert torch.equal(probs.grad, torch.ones_like(probs))
    assert buffer.dispatch.call_count == (2 if cache is False else 1)
    assert buffer.dispatch.call_args_list[0].kwargs["do_expand"]
    assert buffer.combine.call_args.args[1] is handle
    assert torch.equal(buffer.combine.call_args.kwargs["topk_weights"], torch.ones(6))
    if replay is None:
        assert buffer.dispatch.call_args.kwargs["num_max_tokens_per_rank"] == 128
        assert buffer.dispatch.call_args.kwargs["do_cpu_sync"]
        assert buffer.capture.call_count == event.current_stream_wait.call_count == 2
    else:
        assert "dispatched" not in replay
        assert buffer.capture.call_count == event.current_stream_wait.call_count == 0
        assert "num_sms" not in buffer.combine.call_args.kwargs
        if not cache:
            assert buffer.dispatch.call_args.kwargs["handle"] is handle
