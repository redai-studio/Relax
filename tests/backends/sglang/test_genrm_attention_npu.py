# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Numerical regressions for the GenRM kernels in the SGLang NPU patch."""

import pytest
import torch


@pytest.fixture(scope="module", autouse=True)
def require_npu():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Requires one Ascend NPU")


def test_genrm_prefill_crosses_sliding_window_page_boundary():
    from sglang.srt.hardware_backend.npu.attention.genrm_tile_prefill import attention_sinks_prefill

    q = torch.zeros(16, 512, dtype=torch.bfloat16, device="npu")
    k = q.new_zeros(3, 128, 1, 64)
    v = torch.zeros_like(k)
    v[0, 126, 0, 0] = v[0, 127, 0, 1] = v[1, 0, 0, 2] = 1
    out = attention_sinks_prefill(
        q,
        k,
        v,
        q.new_zeros(8),
        torch.tensor([16], dtype=torch.int32, device="npu"),
        torch.tensor([[0, 1, 2]], dtype=torch.int32, device="npu"),
        torch.tensor([270], dtype=torch.int32, device="npu"),
        0.125,
        127,
        8,
        1,
        max_query_length=16,
    )
    # Positions 254 and 255 see [127, 254] and [128, 255]. With zero
    # logits, each visible value gets 1 / (128 tokens + one sink).
    expected = torch.tensor([[0, 1, 1], [0, 0, 1]]) / 129
    actual = out.cpu().float().view(16, 8, 64)[:2, :, :3]
    torch.testing.assert_close(actual, expected[:, None, :].expand_as(actual), atol=1e-5, rtol=0)


def test_genrm_prefill_ignores_unwritten_kv_tail():
    from sglang.srt.hardware_backend.npu.attention.genrm_tile_prefill import attention_sinks_prefill

    q = torch.zeros(5, 512, dtype=torch.bfloat16, device="npu")
    k = q.new_zeros(1, 128, 1, 64)
    v = torch.zeros_like(k)
    v[0, 0] = 1
    v[0, 125:] = float("nan")
    out = attention_sinks_prefill(
        q,
        k,
        v,
        q.new_zeros(8),
        torch.tensor([5], dtype=torch.int32, device="npu"),
        torch.tensor([[0]], dtype=torch.int32, device="npu"),
        torch.tensor([125], dtype=torch.int32, device="npu"),
        0.125,
        -1,
        8,
        1,
        max_query_length=5,
    )
    # The five rows see 121 through 125 values and one sink.
    expected = 1 / torch.arange(122, 127).float()
    torch.testing.assert_close(out.cpu().float(), expected[:, None].expand(out.shape), atol=0, rtol=0.004)


def test_genrm_split_decode_respects_sliced_table_width():
    from sglang.srt.hardware_backend.npu.attention.genrm_decode_split import decode

    q = torch.zeros(2, 512, dtype=torch.bfloat16, device="npu")
    k = q.new_zeros(3, 128, 1, 64)
    v = torch.zeros_like(k)
    v[0, 0] = 1
    v[1, 0] = 2
    v[2] = float("nan")
    # Padded lengths cannot expose a column outside the table view.
    table = torch.tensor([[0, 2], [1, 2]], dtype=torch.int32, device="npu")[:, :1]
    lengths = torch.tensor([129, 128], dtype=torch.int32, device="npu")
    out = decode(q, k, v, q.new_zeros(8), table, lengths)
    expected = torch.tensor([1, 2]) / 129
    torch.testing.assert_close(out.cpu().float(), expected[:, None].expand(out.shape), atol=1e-5, rtol=0)
