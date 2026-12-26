# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Validation memoization must not hide changed boundaries or validation
errors."""

import pytest
import torch


def _install(monkeypatch):
    from megatron.core.ssm import gated_delta_net

    from relax.backends.megatron.model import _patch_gdn_cu_seqlens_validation

    calls = []

    class GDN:
        def _resolve_cu_seqlens(self, padded, actual, length, name, cp_size=1):
            cu = padded if padded is not None else actual
            calls.append((length, cp_size))
            if cu is None or int(cu[-1]) != length:
                raise ValueError("invalid boundaries")
            return cu

    monkeypatch.setattr(gated_delta_net, "GatedDeltaNet", GDN)
    _patch_gdn_cu_seqlens_validation()
    installed = GDN._resolve_cu_seqlens
    _patch_gdn_cu_seqlens_validation()
    assert GDN._resolve_cu_seqlens is installed
    return GDN(), calls


def test_reuses_only_same_unchanged_boundaries_and_geometry(monkeypatch):
    gdn, calls = _install(monkeypatch)
    cu = torch.tensor([0, 4])
    for name in ("q", "kv", "q"):
        assert gdn._resolve_cu_seqlens(None, cu, 4, name) is cu
    assert len(calls) == 1
    cu = cu.clone()
    assert gdn._resolve_cu_seqlens(None, cu, 4, "q") is cu
    assert gdn._resolve_cu_seqlens(None, cu, 4, "q", cp_size=2) is cu
    assert calls == [(4, 1), (4, 1), (4, 2)]
    cu[-1] = 3
    with pytest.raises(ValueError):
        gdn._resolve_cu_seqlens(None, cu, 4, "q", cp_size=2)
    with pytest.raises(ValueError):
        gdn._resolve_cu_seqlens(None, cu, 4, "q", cp_size=2)
    assert len(calls) == 5


def test_inference_tensors_bypass_cache(monkeypatch):
    gdn, calls = _install(monkeypatch)
    with torch.inference_mode():
        cu = torch.tensor([0, 4])
        for _ in range(2):
            assert gdn._resolve_cu_seqlens(None, cu, 4, "q") is cu
    assert len(calls) == 2
