# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check installed FLA 0.5.2 static convolution and output-config policies."""

from __future__ import annotations

import importlib

import pytest


@pytest.mark.parametrize("enabled", [False, True])
def test_static_nb_key_preserves_disabled_lengths(enabled: bool) -> None:
    pytest.importorskip("fla")
    conv_policy = importlib.import_module("fla.modules.conv.triton.conv_policy")
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("RELAX_FLA_CONV_NB_MODE", "original")
            patch.setenv("RELAX_QWEN38_FLA_CONV_CACHE_REUSE", str(int(enabled)))
            importlib.reload(conv_policy)
            for length in (4096, 16384, 65536, 131072):
                assert conv_policy.conv_nb_kwargs(1, length) == {"NB": 1 if enabled else length // 1024}
    finally:
        importlib.reload(conv_policy)


@pytest.mark.parametrize("enabled", [False, True])
def test_static_output_configs_preserve_default_and_selected_profile(enabled: bool) -> None:
    pytest.importorskip("fla")
    chunk_o = importlib.import_module("fla.ops.common.chunk_o")
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv("RELAX_QWEN38_GDN_OUTPUT_SAFE_CONFIG", str(int(enabled)))
            importlib.reload(chunk_o)
            tuner = chunk_o.chunk_fwd_kernel_o.fn
            configs = tuner.configs
            assert len(configs) == (1 if enabled else 3)
            selected = configs[0 if enabled else 1]
            assert selected.kwargs == {"BK": 64, "BV": 64}
            assert selected.num_warps == 4
            assert selected.num_stages == 3
    finally:
        importlib.reload(chunk_o)
