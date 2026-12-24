# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise real installed SGLang Qwen3.8 PLE shard loading on CPU."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.backends.sglang.weight_loading_utils import qwen38_ple_model


_SHARD_PARAM = "ple.ngram_embedding.weight"


def _shard_name(shard_idx: int) -> str:
    return f"ple.ngram_embedding.shard_{shard_idx}.weight"


def _require_fp8_cast(source_dtype: torch.dtype, target_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("This PyTorch build has no float8_e4m3fn dtype")
    try:
        source = torch.linspace(-2.1, 3.7, 15).reshape(5, 3).to(source_dtype)
        expected = source.to(target_dtype)
    except (RuntimeError, NotImplementedError) as error:
        pytest.skip(f"This PyTorch build does not support the required FP8 cast: {error}")
    return source, expected


@pytest.fixture
def ple_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., tuple[Any, Any]]:
    monkeypatch.setenv("FLASHINFER_WORKSPACE_BASE", str(tmp_path))
    pytest.importorskip("sglang")
    return qwen38_ple_model


@pytest.mark.parametrize(
    "shard_idx,row_start,row_end",
    [
        (0, 0, 3),
        (1, 3, 6),
        (2, 6, 9),
        (3, 9, 11),
    ],
)
def test_qwen38_ple_copy_updates_only_overlapping_rows(
    ple_loader: Callable[..., tuple[Any, Any]], shard_idx: int, row_start: int, row_end: int
) -> None:
    # org_vocab_size=11 with split_ngram_parts=4 yields shard_size=3 and a 2-row tail shard.
    model, emb = ple_loader(torch.full((4, 3), -1.0), start=4, org_vocab_size=11, split_ngram_parts=4)
    source = torch.arange((row_end - row_start) * 3, dtype=torch.float32).reshape(-1, 3)
    expected = emb.weight.detach().clone()
    for global_row in range(max(4, row_start), min(8, row_end)):
        expected[global_row - 4] = source[global_row - row_start]
    pointer = emb.weight.data_ptr()

    loaded = model.load_weights([(_shard_name(shard_idx), source)])

    assert _SHARD_PARAM in loaded
    torch.testing.assert_close(emb.weight, expected, rtol=0, atol=0)
    assert emb.weight.data_ptr() == pointer


def test_qwen38_ple_copy_reloads_noncontiguous_source_in_place(ple_loader: Callable[..., tuple[Any, Any]]) -> None:
    model, emb = ple_loader(torch.zeros(5, 3, dtype=torch.bfloat16), start=5, org_vocab_size=10, split_ngram_parts=2)
    pointer = emb.weight.data_ptr()
    for offset in (1, 10):
        source = (torch.arange(15, dtype=torch.bfloat16).reshape(3, 5) + offset).t()
        assert not source.is_contiguous()
        loaded = model.load_weights([(_shard_name(1), source)])
        assert _SHARD_PARAM in loaded
        torch.testing.assert_close(emb.weight, source, rtol=0, atol=0)
        assert emb.weight.data_ptr() == pointer


@pytest.mark.parametrize(
    "source_dtype,target_dtype", [(torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32)]
)
def test_qwen38_ple_copy_converts_dtype(
    ple_loader: Callable[..., tuple[Any, Any]], source_dtype: torch.dtype, target_dtype: torch.dtype
) -> None:
    source = torch.linspace(-2.1, 3.7, 15, dtype=source_dtype).reshape(5, 3)
    model, emb = ple_loader(torch.zeros(5, 3, dtype=target_dtype), start=5, org_vocab_size=10, split_ngram_parts=2)
    pointer = emb.weight.data_ptr()

    loaded = model.load_weights([(_shard_name(1), source)])

    assert _SHARD_PARAM in loaded
    torch.testing.assert_close(emb.weight, source.to(target_dtype), rtol=0, atol=0)
    assert emb.weight.data_ptr() == pointer


def test_qwen38_ple_copy_downcasts_bf16_shard_into_fp8_table_in_place(
    ple_loader: Callable[..., tuple[Any, Any]],
) -> None:
    fp8 = getattr(torch, "float8_e4m3fn", None)
    if fp8 is None:
        pytest.skip("This PyTorch build has no float8_e4m3fn dtype")
    source, expected = _require_fp8_cast(torch.bfloat16, fp8)
    model, emb = ple_loader(torch.empty(5, 3, dtype=fp8), start=5, org_vocab_size=10, split_ngram_parts=2)
    pointer = emb.weight.data_ptr()

    loaded = model.load_weights([(_shard_name(1), source)])

    assert _SHARD_PARAM in loaded
    assert emb.weight.dtype == fp8
    torch.testing.assert_close(emb.weight.float(), expected.float(), rtol=0, atol=0)
    assert emb.weight.data_ptr() == pointer


def test_qwen38_ple_copy_fp8_shard_auto_switches_bf16_table_then_reloads_in_place(
    ple_loader: Callable[..., tuple[Any, Any]],
) -> None:
    fp8 = getattr(torch, "float8_e4m3fn", None)
    if fp8 is None:
        pytest.skip("This PyTorch build has no float8_e4m3fn dtype")
    first, _ = _require_fp8_cast(fp8, torch.bfloat16)
    second = torch.linspace(0.5, 4.5, 15).reshape(5, 3).to(fp8)
    model, emb = ple_loader(torch.zeros(5, 3, dtype=torch.bfloat16), start=5, org_vocab_size=10, split_ngram_parts=2)

    loaded = model.load_weights([(_shard_name(1), first)])

    assert _SHARD_PARAM in loaded
    assert emb.weight.dtype == fp8
    torch.testing.assert_close(emb.weight.float(), first.float(), rtol=0, atol=0)

    fp8_pointer = emb.weight.data_ptr()
    loaded = model.load_weights([(_shard_name(1), second)])

    assert _SHARD_PARAM in loaded
    assert emb.weight.dtype == fp8
    torch.testing.assert_close(emb.weight.float(), second.float(), rtol=0, atol=0)
    assert emb.weight.data_ptr() == fp8_pointer


def test_qwen38_ple_copy_fp8_shard_rejects_bf16_pinned_host_auto_switch(
    ple_loader: Callable[..., tuple[Any, Any]],
) -> None:
    fp8 = getattr(torch, "float8_e4m3fn", None)
    if fp8 is None:
        pytest.skip("This PyTorch build has no float8_e4m3fn dtype")
    source, _ = _require_fp8_cast(fp8, torch.bfloat16)
    model, emb = ple_loader(
        torch.zeros(5, 3, dtype=torch.bfloat16),
        start=5,
        org_vocab_size=10,
        split_ngram_parts=2,
        pinned_host=True,
    )
    pointer = emb.weight.data_ptr()

    with pytest.raises(ValueError, match="fp8 PLE auto-switch is unsupported"):
        model.load_weights([(_shard_name(1), source)])

    assert emb.weight.dtype == torch.bfloat16
    assert emb.weight.data_ptr() == pointer
