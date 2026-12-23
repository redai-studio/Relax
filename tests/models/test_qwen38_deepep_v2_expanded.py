# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Unit tests for Qwen3.8/Qwen4 expanded DeepEP v2 manager."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import torch

from relax.utils.env import Envs


def test_deepep_v2_expanded_env_defaults(monkeypatch):
    for key in ("RELAX_QWEN38_DEEPEP_V2_EXPANDED", "RELAX_QWEN38_DEEPEP_V2_DETERMINISTIC"):
        monkeypatch.delenv(key, raising=False)
    assert Envs.RELAX_QWEN38_DEEPEP_V2_EXPANDED is False
    assert Envs.RELAX_QWEN38_DEEPEP_V2_DETERMINISTIC is False


def test_deepep_v2_expanded_deterministic_source_guard():
    from relax.models.qwen3_8.ops import moe_deepep_v2_expanded as mod

    src = inspect.getsource(mod.install_deepep_v2_expanded)
    assert "RELAX_QWEN38_DEEPEP_V2_DETERMINISTIC" in src
    assert "self.buffer.deterministic" in src
    assert "do_expand=True" in inspect.getsource(mod._Qwen38ExpandedDispatch)


def test_deepep_v2_expanded_combine_replay_hook_cpu(monkeypatch):
    """Verify `_Qwen38ExpandedCombine` cooperates with `qsa_cp.replay_output`
    when available and runs directly otherwise."""
    from relax.models.qwen3_8 import qsa_cp
    from relax.models.qwen3_8.ops.moe_deepep_v2_expanded import _Qwen38ExpandedCombine

    calls: list[str] = []

    class _FakeBuffer:
        def combine(self, x, handle, num_sms=None, **kwargs):
            calls.append("combine")
            return x * 2.0, None, None

        def dispatch(self, grad, handle=None, do_expand=True, num_sms=None, **kwargs):
            calls.append("dispatch_bwd")
            return grad * 2.0, None, None, None, None

    handle = SimpleNamespace(num_sms=64)
    buf = _FakeBuffer()

    # 1. Without replay_output, combine runs directly.
    monkeypatch.setenv("RELAX_QWEN38_QSA_CP", "0")
    monkeypatch.setenv("RELAX_QWEN38_QSA_RECOMPUTE_REPLAY", "0")
    x = torch.randn(4, 8, requires_grad=True)
    y = _Qwen38ExpandedCombine.apply(buf, x, handle, False, False)
    assert torch.equal(y, x * 2.0)
    assert calls == ["combine"]
    y.sum().backward()
    assert torch.equal(x.grad, torch.full_like(x, 2.0))
    assert calls == ["combine", "dispatch_bwd"]

    # 2. When qsa_cp.replay_output is present and enabled, combine routes through it.
    cached: dict[str, tuple[torch.Tensor]] = {}

    def _fake_replay_output(kind, owner, build):
        if kind not in cached:
            cached[kind] = build()
        return cached[kind]

    monkeypatch.setenv("RELAX_QWEN38_QSA_CP", "1")
    monkeypatch.setenv("RELAX_QWEN38_QSA_RECOMPUTE_REPLAY", "1")
    monkeypatch.setattr(qsa_cp, "replay_output", _fake_replay_output, raising=False)
    calls.clear()
    x1 = torch.randn(4, 8, requires_grad=True)
    y1 = _Qwen38ExpandedCombine.apply(buf, x1, handle, False, False)
    y2 = _Qwen38ExpandedCombine.apply(buf, x1, handle, False, False)
    assert torch.equal(y1, y2)
    assert calls == ["combine"]
    y2.sum().backward()
    assert torch.equal(x1.grad, torch.full_like(x1, 2.0))
    assert calls == ["combine", "dispatch_bwd"]
