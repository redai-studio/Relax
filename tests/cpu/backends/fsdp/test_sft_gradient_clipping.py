# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest
import torch

from relax.backends.fsdp.sft import clip_sharded_gradients


def test_sft_clipping_without_gradients_keeps_collective_and_noop(monkeypatch):
    group = object()
    calls = []
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, group: calls.append(group))
    monkeypatch.setattr(torch, "_foreach_mul_", lambda *args: pytest.fail("Empty gradients must not launch foreach"))
    result = clip_sharded_gradients([SimpleNamespace(device=torch.device("cpu"), grad=None)], 1.0, group)
    assert calls == [group]
    assert result == 0
