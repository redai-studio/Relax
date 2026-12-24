# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise real installed SGLang Qwen3.8 PLE CUDA-to-pinned-host shard loading."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.backends.sglang.weight_loading_utils import qwen38_ple_model


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA-to-pinned-host PLE copy requires a GPU")


@pytest.fixture
def ple_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., tuple[Any, Any]]:
    monkeypatch.setenv("FLASHINFER_WORKSPACE_BASE", str(tmp_path))
    pytest.importorskip("sglang")
    return qwen38_ple_model


@pytest.mark.parametrize("noncontiguous", [False, True])
def test_qwen38_ple_copy_cuda_to_pinned_host_is_ready_on_return(
    ple_loader: Callable[..., tuple[Any, Any]], noncontiguous: bool
) -> None:
    shape = (257, 32)
    model, emb = ple_loader(
        torch.empty(shape, dtype=torch.bfloat16, pin_memory=True),
        start=shape[0],
        org_vocab_size=2 * shape[0],
        split_ngram_parts=2,
        pinned_host=True,
    )
    pointer = emb.weight.data_ptr()
    for offset in (1, 2):
        expected = (torch.arange(shape[0] * shape[1]).reshape(shape) % 97 + offset).to(torch.bfloat16)
        source = expected.cuda()
        if noncontiguous:
            source = source.t().contiguous().t()
            assert not source.is_contiguous()
        # Queue the write immediately before copying. Do not synchronize before
        # the CPU assertion: successful return must make host rows readable.
        source.add_(1)
        loaded = model.load_weights([("ple.ngram_embedding.shard_1.weight", source)])
        assert "ple.ngram_embedding.weight" in loaded
        torch.testing.assert_close(emb.weight, expected + 1, rtol=0, atol=0)
        assert emb.weight.data_ptr() == pointer
        assert emb.weight.is_pinned()
