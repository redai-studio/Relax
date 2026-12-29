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
    from relax.backends.fsdp_turbo.performance_ops.qsa_grouped_ascendc import binding

    ops = binding()
    torch.manual_seed(20261207)
    total, heads, dim = sum(lengths), 2, 256
    q = torch.randn(total, heads, dim).bfloat16()
    k = torch.randn(total, 1, dim).bfloat16()
    v = torch.randn_like(k)
    dout = torch.randn_like(q)
    out, lse, expected = reference(q, k, v, dout.float(), lengths, used)
    # Plan active groups only. Query offsets still include all storage rows.
    descriptors, start = [], 0
    for stored, valid in zip(lengths, used, strict=True):
        for offset in range(0, valid, 4):
            descriptors.append([start + offset, min(4, valid - offset), offset, (stored + 3) // 4])
        start += stored
    starts = [start for start, n in zip(accumulate(lengths, initial=0), lengths) for _ in range(n)]
    origin = torch.tensor(starts, dtype=torch.int32)
    rows = torch.arange(total, dtype=torch.int32)
    slots = torch.arange(3, dtype=torch.int32)
    carrier = torch.where(slots <= ((rows - origin) // 4)[:, None], origin[:, None] + slots * 4, -1)
    ids, counts, mask = ops.qsa_group_plan(
        carrier.npu(),
        rows[None].npu(),
        torch.tensor(descriptors, dtype=torch.int32).npu(),
        4,
        64,
        (max(lengths) + 3) // 4,
    )
    ids, counts = ids.unsqueeze(0), counts.unsqueeze(0)
    cu = torch.tensor([0, *list(accumulate(lengths))], dtype=torch.int64).npu()
    # Match the production KV tile read at the last incomplete block.
    pad = (-lengths[-1]) % 4
    actual = ops.qsa_grouped_attention_grad(
        q.npu(),
        torch.nn.functional.pad(k, (0, 0, 0, 0, 0, pad)).npu(),
        torch.nn.functional.pad(v, (0, 0, 0, 0, 0, pad)).npu(),
        dout.npu(),
        out.npu(),
        lse.npu(),
        ids,
        counts,
        [4, 4],
        attn_mask=mask,
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        seqused_q=torch.tensor(used, dtype=torch.int32).npu(),
        layout_sparse_pattern=0,
        softmax_scale=1 / math.sqrt(dim),
        residual_block_mode=0,
    )
    torch.npu.synchronize()
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got[:total].cpu().float(), want, atol=0.08, rtol=0.08)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="Requires an Ascend NPU")
@pytest.mark.parametrize("lengths", [(5,), (7, 4, 13), (17, 49)])
def test_shared_grouped_qsa(lengths):
    from relax.backends.fsdp_turbo.performance_ops.qsa_grouped_ascendc import grouped_attention

    torch.manual_seed(20261229)
    n, dim = sum(lengths), 256
    q = torch.randn(n, 4, dim).bfloat16()
    k = torch.randn(n, 1, dim).bfloat16()
    v = torch.randn_like(k)
    dout = torch.randn_like(q)
    expected, _, grads = reference(q, k, v, dout.float(), lengths, lengths)
    offsets = tuple(accumulate(lengths, initial=0))
    origin = torch.repeat_interleave(torch.tensor(offsets[:-1], dtype=torch.int32), torch.tensor(lengths))
    rows = torch.arange(n, dtype=torch.int32)
    slots = torch.arange(17, dtype=torch.int32)
    carrier = torch.where(slots <= ((rows - origin) // 4)[:, None], origin[:, None] + slots * 4, -1)
    cu = torch.tensor(offsets, dtype=torch.int64).npu()
    inputs = [x.npu().requires_grad_() for x in (q, k, v)]
    extra = (carrier.npu(), rows[None].npu(), cu, cu, offsets, offsets, 1 / math.sqrt(dim))
    with torch.no_grad():
        out_no_grad = grouped_attention(*inputs, *extra)
    out = grouped_attention(*inputs, *extra)
    actual = torch.autograd.grad(out, inputs, dout.npu())
    torch.npu.synchronize()
    for got, want in zip((out_no_grad, out, *actual), (expected, expected, *grads), strict=True):
        torch.testing.assert_close(got.detach().cpu().float(), want, atol=0.08, rtol=0.08)
