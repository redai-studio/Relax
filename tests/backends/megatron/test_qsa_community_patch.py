# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check THD and SBHD layout conversion at the mixed QSA attention boundary."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Mixed QSA dispatch requires CUDA")
@pytest.mark.parametrize("is_thd", [False, True], ids=["SBHD", "THD"])
def test_mixed_dispatch_preserves_tensor_layout(monkeypatch, is_thd):
    from megatron.core.transformer.experimental_attention_variant import qsa

    from relax.models.qwen3_8 import qsa_community
    from relax.models.qwen3_8.ops import qsa_mixed_ops

    torch.manual_seed(65)
    batch, length = (1 if is_thd else 2), 5
    values = [torch.randn(length, batch, heads, 256, device="cuda", dtype=torch.bfloat16) for heads in (12, 1, 1)]
    selection = SimpleNamespace(
        selected_ids=torch.zeros(batch * length, 1, device="cuda", dtype=torch.int32),
        compress_ratio=4,
        positions=torch.zeros(batch, length, device="cuda", dtype=torch.int32),
    )
    native = Mock()
    attention = Mock(side_effect=lambda q, k, v, *args: q + k + v)
    monkeypatch.setattr(qsa.QSACoreAttention, "_relax_native_id_sparse_forward", native)
    monkeypatch.setattr(qsa_mixed_ops, "attention_for_selection", attention)

    inputs = [value.squeeze(1) if is_thd else value for value in values]
    owner = SimpleNamespace(softmax_scale=0.125)
    output = qsa_community._community_id_sparse_forward(owner, *inputs, selection, is_thd)

    native.assert_not_called()
    attention.assert_called_once()
    q, k, v, selected, scale, packed = attention.call_args.args
    for actual, source in zip((q, k, v), values, strict=True):
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, source.transpose(0, 1), rtol=0, atol=0)
    assert selected is selection and scale == owner.softmax_scale and packed is is_thd
    expected = sum(values).reshape(length, batch, 12 * 256)
    torch.testing.assert_close(output, expected.squeeze(1) if is_thd else expected, rtol=0, atol=0)
