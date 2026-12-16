# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist


def _oracle(width, size, rank):
    # Enumerate natural chunks then select owners; independent of inverse-index arithmetic.
    cuts = torch.linspace(0, width // (2 * size), 5, dtype=torch.float64).long()
    widths = cuts.diff().repeat_interleave(2 * size).tolist()
    owner = [*range(size), *reversed(range(size))] * 4
    offset = 0
    rows = []
    for n, peer in zip(widths, owner, strict=True):
        if peer == rank:
            rows.extend(range(offset, offset + n))
        offset += n
    return torch.tensor(rows, dtype=torch.long)


@pytest.mark.parametrize("size", [2, 4, 8])
def test_packed_positions_and_bridge(monkeypatch, size):
    from relax.models.qwen3_8.ops.qsa_cute.triton_qsa_select import qsa_cp_layout_static
    from relax.models.qwen3_8.quad_zigzag import _preprocess

    monkeypatch.setenv("RELAX_QWEN38_CP_QUAD_ZIGZAG", "1")
    widths = [2 * size, 4 * size, 34 * size]
    bounds = [0, widths[0], sum(widths[:2]), sum(widths)]
    cu = torch.tensor(bounds, dtype=torch.int32)
    full = torch.arange(sum(widths))
    lengths = [w - 1 for w in widths]
    keep = torch.arange(max(widths))[None, :] < torch.tensor(lengths)[:, None]
    inputs = torch.arange(3 * max(widths), dtype=torch.float64).view(3, -1).requires_grad_()
    packed_full = torch.cat(
        [torch.nn.functional.pad(row[mask], (0, 1)) for row, mask in zip(inputs, keep, strict=True)]
    )
    grads = []
    for rank in range(size):
        oracle = torch.cat([_oracle(w, size, rank) + start for start, w in zip(bounds, widths, strict=False)])
        rows, reorder = qsa_cp_layout_static(cu, len(full) // size, size, rank, "per_document")
        assert torch.equal(rows, oracle)
        assert torch.equal(reorder.argsort().view(size, -1)[rank], oracle)
        groups = SimpleNamespace(
            tp=SimpleNamespace(size=lambda: 1), cp=SimpleNamespace(size=lambda: size, rank=lambda: rank)
        )
        local, params = _preprocess(inputs, keep, pg_collection=groups)
        assert torch.equal(params.cu_seqlens_q_padded, cu)
        assert torch.equal(local[0], packed_full[oracle])
        grads.append(torch.autograd.grad(local.sum(), inputs, retain_graph=True)[0])
    assert torch.equal(sum(grads), keep.double())


def test_1m_ordinal_causal_width(monkeypatch):
    from relax.models.qwen3_8.ops.qsa_cute.cp_ordinal import _batches

    monkeypatch.setenv("RELAX_QWEN38_CP_QUAD_ZIGZAG", "1")
    for width in (1048576, 1048576 - 16):
        for rank in range(8):
            oracle = _oracle(width, 8, rank)
            assert len(oracle) == width // 8
            for batch in _batches(len(oracle), width // 4, rank, 8):
                assert batch.blocks == (oracle[batch.end - 1].item() + 1) // 4


def _check_ple(group, widths, cu, rows):
    from megatron.core import parallel_state
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.transformer.ple_input_halo_cp import prepare_input_halo_cp

    from relax.backends.megatron.qsa_layout_metadata import bind_physical_layout
    from tests.cpu.backends.megatron.test_ple_input_halo_collectives import _model

    torch.manual_seed(43)
    layer = _model(widths)
    hidden = torch.randn(sum(widths), 1, 8, requires_grad=True)
    grad = torch.randn_like(hidden)
    with patch.object(parallel_state, "get_context_parallel_world_size", return_value=1):
        expected = layer(hidden)
        expected.backward(grad)

    packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu)
    bind_physical_layout(packed, tuple(cu.tolist()))
    layer._cp_packed_seq_params = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu)
    with (
        patch.object(parallel_state, "get_context_parallel_world_size", return_value=group.size()),
        patch.object(parallel_state, "get_context_parallel_rank", return_value=group.rank()),
        patch.object(parallel_state, "get_context_parallel_group", return_value=group),
        patch("torch.cuda.current_device", return_value="cpu"),
    ):
        prepare_input_halo_cp(layer, packed)
        # Short quarters force adaptive transport to gather the full sequence.
        for mode in ("halo", "adaptive"):
            with patch.dict("os.environ", QWEN38_PLE_INPUT_HALO_TRANSPORT=mode):
                local = hidden.detach()[rows].requires_grad_()
                actual = layer(local)
                actual.backward(grad[rows])
                torch.testing.assert_close(actual, expected[rows], rtol=1e-5, atol=1e-6)
                torch.testing.assert_close(local.grad, hidden.grad[rows], rtol=1e-5, atol=1e-6)


def _worker(rank, size, store):
    from megatron.core.context_parallel_layout import routes
    from megatron.core.ssm import mamba_context_parallel as mamba
    from megatron.core.ssm.gated_delta_net import common
    from megatron.core.transformer import multi_token_prediction as mtp

    from relax.models.qwen3_8 import quad_zigzag
    from relax.models.qwen3_8.ops.qsa_cute.collectives import gather_sequence
    from relax.models.qwen3_8.ops.qsa_cute.triton_qsa_select import qsa_cp_layout_static

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=store, world_size=size, rank=rank, timeout=timedelta(seconds=75))
    try:
        quad_zigzag.install()
        group = dist.group.WORLD
        widths = [2 * size, 6 * size, 38 * size]
        cu = torch.tensor([0, widths[0], sum(widths[:2]), sum(widths)], dtype=torch.int32)
        parts = [_oracle(w, size, rank) + a for w, a in zip(widths, cu.tolist(), strict=False)]
        rows = torch.cat(parts)
        full = torch.arange(sum(widths), dtype=torch.int64)
        assert torch.equal(mamba._thd_partitioned_indices(cu, len(full), size, rank), rows)
        segments, length = routes._build_thd_layout_segments(cu.tolist(), size, rank, "zigzag")
        assert length == len(rows)
        for lo, n, offset in segments:
            assert torch.equal(rows[offset : offset + n], full[lo : lo + n])
        queries, reorder = qsa_cp_layout_static(cu, len(rows), size, rank, "per_document")
        assert torch.equal(queries, rows)
        # Fix the selected causal edges independently of CP; compare ownership of dK/dV.
        rnd = torch.Generator().manual_seed(29)
        q, k, v = (torch.randn(len(full), 3, generator=rnd, dtype=torch.float64, requires_grad=True) for _ in range(3))
        ql, kl, vl = (value[rows].detach().requires_grad_() for value in (q, k, v))
        docs = torch.bucketize(full, cu[1:].long(), right=True)
        edges = (docs[:, None] == docs) & (full[:, None] >= full) & (((full[:, None] - full) % 3) == 0)
        expected = (q @ k.T).masked_fill(~edges, -torch.inf).softmax(-1) @ v
        actual = (ql @ gather_sequence(kl, group, reorder).T).masked_fill(~edges[rows], -torch.inf).softmax(-1)
        actual = actual @ gather_sequence(vl, group, reorder)
        expected.square().sum().backward()
        actual.square().sum().backward()
        torch.testing.assert_close(actual, expected[rows])
        for local, dense in zip((ql, kl, vl), (q, k, v), strict=True):
            torch.testing.assert_close(local.grad, dense.grad[rows])

        all_rows = [torch.empty_like(rows) for _ in range(size)]
        dist.all_gather(all_rows, rows)
        idx, inv = common._build_thd_cp_a2a_perm(cu, size, len(full))
        rank_major = torch.cat(all_rows).double().requires_grad_()
        sequential = rank_major[idx]
        assert torch.equal(sequential, full)
        assert torch.equal(inv, torch.cat(all_rows))
        # A causal scan must retain state across all internal quarter boundaries.
        y = torch.cat([part.cumsum(0) for part in sequential.split(widths)])
        y.sum().backward()
        expected_grad = torch.cat([torch.arange(n, 0, -1) for n in widths])
        assert torch.equal(rank_major.grad, expected_grad[inv])

        rolled, reference = full[rows][None], full
        for _ in range(2):
            rolled = mtp._roll_tensor_packed_seq_zigzag_cp(rolled, -1, -1, cu, group, -1)
            reference = torch.cat(
                [torch.nn.functional.pad(part[1:], (0, 1), value=-1) for part in reference.split(widths)]
            )
            assert torch.equal(rolled[0], reference[rows])

        _check_ple(group, widths, cu, rows)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("size", [2, 4, 8])
def test_gloo_gdn_mtp_and_ple(size, tmp_path, monkeypatch):
    monkeypatch.setenv("RELAX_QWEN38_CP_QUAD_ZIGZAG", "1")
    monkeypatch.setenv("QWEN38_PLE_INPUT_HALO_CP", "1")
    # A pytest worker may have already initialized autograd threads that are unsafe to fork.
    torch.multiprocessing.spawn(_worker, args=(size, (tmp_path / "store").as_uri()), nprocs=size)
