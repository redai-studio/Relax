# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Unit tests for the NPU linear-attention conv-weight cache refresh hook."""

from __future__ import annotations

import functools
import sys
import types

import torch
from torch import nn

from relax.backends.sglang import npu_linear_attn_patch


class _FakeLinearAttn(nn.Module):
    def __init__(self, conv_w: torch.Tensor, *, cache_dtype: torch.dtype | None = torch.bfloat16) -> None:
        super().__init__()
        self.conv_weights = conv_w
        if cache_dtype is not None:
            self._conv_weights_t = torch.zeros((conv_w.shape[1], conv_w.shape[0]), dtype=cache_dtype)


class _FakeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn0 = _FakeLinearAttn(torch.arange(24, dtype=torch.float32).reshape(6, 4))
        self.attn1 = _FakeLinearAttn(torch.ones((6, 4), dtype=torch.float32), cache_dtype=None)
        self.linear = nn.Linear(4, 4)


def test_refresh_npu_linear_attn_conv_cache_updates_inplace_and_preserves_storage() -> None:
    model = _FakeModel()
    cached_before = model.attn0._conv_weights_t
    ptr_before = cached_before.data_ptr()

    refreshed = npu_linear_attn_patch.refresh_npu_linear_attn_conv_cache(model)

    assert refreshed == 1
    assert model.attn0._conv_weights_t is cached_before
    assert model.attn0._conv_weights_t.data_ptr() == ptr_before
    assert model.attn0._conv_weights_t.dtype == torch.bfloat16
    expected = model.attn0.conv_weights.transpose(0, 1).contiguous().to(torch.bfloat16)
    assert torch.equal(model.attn0._conv_weights_t, expected)
    assert not hasattr(model.attn1, "_conv_weights_t")


def test_apply_patch_wraps_weight_updater_end_weight_update_idempotently(monkeypatch) -> None:
    model = _FakeModel()
    calls: list[bool] = []

    class _FakeWeightUpdater:
        def get_model(self):
            return model

        def end_weight_update(self, *, run_post_load: bool = False):
            calls.append(run_post_load)
            return None

    fake_mod = types.ModuleType("sglang.srt.model_executor.model_runner_components.weight_updater")
    fake_mod.WeightUpdater = _FakeWeightUpdater
    for pkg in (
        "sglang",
        "sglang.srt",
        "sglang.srt.model_executor",
        "sglang.srt.model_executor.model_runner_components",
    ):
        monkeypatch.setitem(sys.modules, pkg, types.ModuleType(pkg))
    monkeypatch.setitem(sys.modules, fake_mod.__name__, fake_mod)

    assert npu_linear_attn_patch.apply_patch() is True
    wrapped_once = _FakeWeightUpdater.end_weight_update
    assert npu_linear_attn_patch.apply_patch() is True
    assert _FakeWeightUpdater.end_weight_update is wrapped_once

    updater = _FakeWeightUpdater()
    assert updater.end_weight_update(run_post_load=False) is None
    assert calls == [False]
    expected = model.attn0.conv_weights.transpose(0, 1).contiguous().to(torch.bfloat16)
    assert torch.equal(model.attn0._conv_weights_t, expected)


def test_launch_server_with_patches_installs_npu_hook_only_for_npu(monkeypatch) -> None:
    from relax.backends.sglang import sglang_engine

    captured: list[dict] = []

    def _fake_launch_server(_server_args, **kwargs):
        captured.append(kwargs)

    fake_http = types.ModuleType("sglang.srt.entrypoints.http_server")
    fake_http.launch_server = _fake_launch_server
    fake_utils = types.ModuleType("sglang.srt.utils")
    fake_utils.kill_itself_when_parent_died = lambda: None
    for pkg in ("sglang", "sglang.srt", "sglang.srt.entrypoints"):
        monkeypatch.setitem(sys.modules, pkg, types.ModuleType(pkg))
    monkeypatch.setitem(sys.modules, "sglang.srt.entrypoints.http_server", fake_http)
    monkeypatch.setitem(sys.modules, "sglang.srt.utils", fake_utils)
    monkeypatch.setenv("RELAX_OPTIMIZE_ROUTING_REPLAY", "0")
    monkeypatch.setenv("RELAX_MODEL_LOADING_TIMEOUT_S", "0")

    sglang_engine._launch_server_with_patches(
        types.SimpleNamespace(device="cuda", nnodes=1), sglang_engine.os.getppid()
    )
    assert captured[-1] == {}

    sglang_engine._launch_server_with_patches(
        types.SimpleNamespace(device="npu", nnodes=1), sglang_engine.os.getppid()
    )
    hook = captured[-1]["run_scheduler_process_func"]
    assert isinstance(hook, functools.partial)
    assert hook.func is sglang_engine._run_scheduler_with_npu_conv_cache_refresh
