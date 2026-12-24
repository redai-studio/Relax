# Copyright (c) 2026 Relax Authors. All Rights Reserved.
import math
from itertools import accumulate

import pytest
import torch


def reference(q, k, v, dout, lengths, used):
    q, k, v = [t.float().requires_grad_() for t in (q, k, v)]
    output = torch.zeros_like(q)
    lse = torch.zeros((*q.shape[:2], 1))
    start = 0
    for stored, valid in zip(lengths, used):
        scores = torch.einsum(
            "thd,shd->hts", q[start : start + valid], k[start : start + stored].expand(-1, q.shape[1], -1)
        ) / math.sqrt(q.shape[-1])
        causal = torch.arange(stored)[None, :] <= torch.arange(valid)[:, None]
        scores = scores.masked_fill(~causal[None], -torch.inf)
        output[start : start + valid] = torch.einsum(
            "hts,shd->thd", scores.softmax(-1), v[start : start + stored].expand(-1, q.shape[1], -1)
        )
        lse[start : start + valid, :, 0] = scores.logsumexp(-1).transpose(0, 1).detach()
        start += stored
    grads = torch.autograd.grad((output * dout).sum(), (q, k, v))
    return output.detach(), lse, grads


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="Requires an Ascend NPU")
@pytest.mark.parametrize("lengths,used", [([8, 4], [4, 4]), ([5], [5])])
def test_grouped_backward_storage_and_tail(lengths, used):
    from qwen38_fused_train_ops.grouped_qsa import binding

    ops = binding()
    torch.manual_seed(20261207)
    total, heads, dim = sum(lengths), 2, 64
    q = torch.randn(total, heads, dim).bfloat16()
    k = torch.randn(total, 1, dim).bfloat16()
    v = torch.randn_like(k)
    dout = torch.randn_like(q)
    out, lse, expected = reference(q, k, v, dout.float(), lengths, used)
    descriptors, empty, start = [], [], 0
    for stored, valid in zip(lengths, used):
        for offset in range(0, stored, 4):
            n = min(4, max(0, valid - offset))
            descriptors.append([start + offset, max(1, n), offset if n else 0, (stored + 3) // 4])
            empty.append(n == 0)
        start += stored
    raw_ids = torch.tensor([0, 1], dtype=torch.int32).repeat(1, total, 1).npu()
    raw_counts = torch.tensor([[(i + 1) // 4 for length in lengths for i in range(length)]], dtype=torch.int32).npu()
    ids, counts, mask = ops.plan(
        raw_ids, raw_counts, torch.tensor(descriptors, dtype=torch.int32).npu(), 4, 64, (max(lengths) + 3) // 4
    )
    for group, inactive in enumerate(empty):
        if inactive:
            counts[0, group] = 0
    ids, counts = ids.unsqueeze(1), counts.unsqueeze(1)
    cu = torch.tensor([0] + list(accumulate(lengths)), dtype=torch.int64).npu()
    actual = ops.backward(
        q.npu(),
        k.npu(),
        v.npu(),
        dout.npu(),
        out.bfloat16().npu(),
        lse.npu(),
        ids,
        counts,
        mask,
        cu,
        cu,
        torch.tensor(used, dtype=torch.int32).npu(),
        4,
        1 / math.sqrt(dim),
    )
    torch.npu.synchronize()
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got.cpu().float(), want, atol=0.08, rtol=0.08)
