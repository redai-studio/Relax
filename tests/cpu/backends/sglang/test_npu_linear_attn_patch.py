# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Unit tests for the NPU linear-attention conv-weight cache refresh hook."""

from __future__ import annotations

import functools
import sys
import types

import torch
from torch import nn

from relax.backends.sglang import npu_linear_attn_patch


def _fake_model() -> nn.Module:
    model = nn.Module()
    model.attn0, model.attn1, model.linear = nn.Module(), nn.Module(), nn.Linear(4, 4)
    model.attn0.conv_weights = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    model.attn0._conv_weights_t = torch.zeros((4, 6), dtype=torch.bfloat16)
    model.attn1.conv_weights = torch.ones((6, 4), dtype=torch.float32)
    return model


def test_refresh_npu_linear_attn_conv_cache_updates_inplace_and_preserves_storage() -> None:
    model = _fake_model()
    cached_before, ptr_before = model.attn0._conv_weights_t, model.attn0._conv_weights_t.data_ptr()
    assert npu_linear_attn_patch.refresh_npu_linear_attn_conv_cache(model) == 1
    assert model.attn0._conv_weights_t is cached_before and model.attn0._conv_weights_t.data_ptr() == ptr_before
    expected = model.attn0.conv_weights.transpose(0, 1).contiguous().to(torch.bfloat16)
    assert torch.equal(model.attn0._conv_weights_t, expected) and not hasattr(model.attn1, "_conv_weights_t")


def test_apply_patch_wraps_weight_updater_idempotently_and_hooks_npu_only(monkeypatch) -> None:
    from relax.backends.sglang import sglang_engine

    model, calls, captured = _fake_model(), [], []

    class _FakeWeightUpdater:
        def get_model(self):
            return model

        def end_weight_update(self, *, run_post_load: bool = False):
            calls.append(run_post_load)

    mods = {
        "sglang": types.ModuleType("sglang"),
        "sglang.srt": types.ModuleType("sglang.srt"),
        "sglang.srt.entrypoints": types.ModuleType("sglang.srt.entrypoints"),
        "sglang.srt.model_executor": types.ModuleType("sglang.srt.model_executor"),
        "sglang.srt.model_executor.model_runner_components": types.ModuleType(
            "sglang.srt.model_executor.model_runner_components"
        ),
        "sglang.srt.model_executor.model_runner_components.weight_updater": types.SimpleNamespace(
            WeightUpdater=_FakeWeightUpdater
        ),
        "sglang.srt.entrypoints.http_server": types.SimpleNamespace(
            launch_server=lambda _sa, **kw: captured.append(kw)
        ),
        "sglang.srt.utils": types.SimpleNamespace(kill_itself_when_parent_died=lambda: None),
    }
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)

    assert npu_linear_attn_patch.apply_patch() is True
    wrapped_once = _FakeWeightUpdater.end_weight_update
    assert npu_linear_attn_patch.apply_patch() is True and _FakeWeightUpdater.end_weight_update is wrapped_once
    assert _FakeWeightUpdater().end_weight_update(run_post_load=False) is None and calls == [False]
    expected = model.attn0.conv_weights.transpose(0, 1).contiguous().to(torch.bfloat16)
    assert torch.equal(model.attn0._conv_weights_t, expected)

    monkeypatch.setenv("RELAX_OPTIMIZE_ROUTING_REPLAY", "0")
    monkeypatch.setenv("RELAX_MODEL_LOADING_TIMEOUT_S", "0")
    ppid = sglang_engine.os.getppid()
    sglang_engine._launch_server_with_patches(types.SimpleNamespace(device="cuda", nnodes=1), ppid)
    assert captured[-1] == {}
    sglang_engine._launch_server_with_patches(types.SimpleNamespace(device="npu", nnodes=1), ppid)
    hook = captured[-1]["run_scheduler_process_func"]
    assert (
        isinstance(hook, functools.partial) and hook.func is sglang_engine._run_scheduler_with_npu_conv_cache_refresh
    )
