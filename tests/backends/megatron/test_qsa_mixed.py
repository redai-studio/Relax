# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Validate mixed QSA against FP32 attention and pinned image kernels."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _routes(lengths: tuple[int, ...], budget: int):
    from megatron.core.transformer.experimental_attention_variant import qsa

    positions = torch.cat([torch.arange(length, device="cuda") for length in lengths]).int().unsqueeze(0)
    docs = torch.cat([torch.full((length,), doc, device="cuda") for doc, length in enumerate(lengths)]).int()
    length = sum(lengths)
    columns = max(lengths) // 4
    scores = torch.rand((length, columns), device="cuda")
    scores.masked_fill_(torch.arange(columns, device="cuda") >= (positions[0, :, None] + 1) // 4, -torch.inf)
    top = scores.topk(min(columns, budget), dim=-1)
    ids = top.indices.masked_fill(~torch.isfinite(top.values), -1).int()
    ids = torch.nn.functional.pad(ids, (0, budget - ids.shape[1]), value=-1)
    bounds = [0]
    for value in lengths:
        bounds.append(bounds[-1] + value)
    selection = qsa.QSASelection(
        doc_ids=docs.unsqueeze(0),
        positions=positions,
        selected_bits=None,
        bits_per_row=0,
        bits_per_row_t=torch.tensor(0, device="cuda"),
        compress_ratio=4,
        all_selected=False,
        selected_ids=ids,
    )
    selection._relax_qsa_mixed_bounds = tuple(bounds)
    return selection


def _reference(inputs: list[torch.Tensor], indices: torch.Tensor, upstream: torch.Tensor):
    """Query chunks bound memory; no production attention/mask implementation
    used."""
    q, k, v = inputs
    num_q_heads, num_kv_heads, head_dim = q.shape[1], k.shape[1], q.shape[2]
    group_size = num_q_heads // num_kv_heads
    k_fp32 = k.float().detach()
    v_fp32 = v.float().detach()
    output = torch.empty_like(q, dtype=torch.float32)
    dq = torch.empty_like(q, dtype=torch.float32)
    dk, dv = torch.zeros_like(k_fp32), torch.zeros_like(v_fp32)
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        for start in range(0, q.shape[0], 64):
            end = min(start + 64, q.shape[0])
            query = q[start:end].float().detach().requires_grad_()
            selected = indices[start:end].long()
            valid = selected >= 0
            selected = selected.clamp_min(0)
            keys = k_fp32[selected].detach().requires_grad_()
            values = v_fp32[selected].detach().requires_grad_()
            scores = torch.einsum("ckgd,cskd->ckgs", query.unflatten(1, (num_kv_heads, group_size)), keys) * (
                head_dim**-0.5
            )
            weights = torch.softmax(scores.masked_fill(~valid[:, None, None], -torch.inf), dim=-1)
            result = torch.einsum("ckgs,cskd->ckgd", weights, values).flatten(1, 2)
            grad_q, grad_k, grad_v = torch.autograd.grad(result, (query, keys, values), upstream[start:end].float())
            output[start:end], dq[start:end] = result.detach(), grad_q
            flat_selected = selected.reshape(-1)
            dk.index_add_(0, flat_selected, grad_k.reshape(-1, num_kv_heads, head_dim))
            dv.index_add_(0, flat_selected, grad_v.reshape(-1, num_kv_heads, head_dim))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    return output, dq, dk, dv


def _metrics(got: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    actual, reference = got.float().flatten(), expected.float().flatten()
    diff = actual - reference
    return {
        "relative_l2": (diff.norm() / reference.norm().clamp_min(1e-12)).item(),
        "max_abs": diff.abs().max().item(),
        "cosine": torch.nn.functional.cosine_similarity(actual, reference, dim=0).item(),
    }


def _run_case(lengths: tuple[int, ...], budget: int, geometry=(12, 1)) -> None:
    from relax.models.qwen3_8 import qsa_community as patch
    from relax.models.qwen3_8.ops.qsa_mixed_ops.routes import token_routes

    torch.manual_seed(20261013)
    selection = _routes(lengths, budget)
    length = sum(lengths)
    values = [
        torch.randn(length, heads, 256, dtype=torch.bfloat16, device="cuda")
        for heads in (geometry[0], geometry[1], geometry[1])
    ]
    actual_inputs = [value.detach().requires_grad_() for value in values]
    upstream = torch.randn_like(values[0])
    actual = patch._community_id_sparse_forward(
        SimpleNamespace(softmax_scale=256**-0.5), *actual_inputs, selection, True
    ).reshape_as(values[0])
    gradients = torch.autograd.grad(actual, actual_inputs, upstream)
    indices = torch.nn.functional.pad(token_routes(selection, 1, length)[0], (0, 1), value=-1)
    bases = torch.cat(
        [
            torch.full((n,), base, device="cuda", dtype=torch.int32)
            for n, base in zip(lengths, selection._relax_qsa_mixed_bounds)
        ]
    )
    selected = selection.selected_ids
    complete = selected[..., None] * 4 + torch.arange(4, device="cuda") + bases[:, None, None]
    complete = complete.masked_fill(selected[..., None] < 0, -1).flatten(1)
    positions = selection.positions[0]
    tail = bases[:, None] + ((positions[:, None] + 1) // 4) * 4 + torch.arange(4, device="cuda")
    tail = tail.masked_fill(tail > (bases + positions)[:, None], -1)
    independent_indices = torch.cat((complete, tail), dim=1).int()
    assert torch.equal(indices, independent_indices), "selected blocks/document offsets/causal tail differ"
    indices = independent_indices
    indices._qsa_bounds = selection._relax_qsa_mixed_bounds
    expected = _reference(values, indices, upstream)
    report = {"geometry": geometry, "lengths": lengths, "block_budget": budget, "fp32": {}, "reference": {}}
    for name, got, want in zip(("output", "dq", "dk", "dv"), (actual, *gradients), expected):
        assert torch.isfinite(got).all(), name
        metrics = _metrics(got, want)
        report["fp32"][name] = metrics
        assert metrics["relative_l2"] < 0.02, (name, metrics)
        assert metrics["cosine"] > 0.9997, (name, metrics)
    source = os.environ.get("QSA_MIXED_REFERENCE_RUNTIME")
    # Empty-document handling is an intentional fix to the source mixed dispatcher.
    if source and all(lengths):
        if source not in sys.path:
            sys.path.insert(0, source)
        from qsa_mixed_tp2 import attention as source_attention

        source_inputs = [value.detach().clone().requires_grad_() for value in values]
        source_output = source_attention(*source_inputs, indices, 256**-0.5)
        source_gradients = torch.autograd.grad(source_output, source_inputs, upstream)
        for name, got, want in zip(
            ("output", "dq", "dk", "dv"), (actual, *gradients), (source_output, *source_gradients)
        ):
            metrics = _metrics(got, want)
            report["reference"][name] = metrics
            assert metrics["relative_l2"] < 0.002, (name, metrics)
    print("QSA_MIXED_PRECISION " + json.dumps(report), flush=True)
    destination = os.environ.get("QSA_MIXED_PRECISION_REPORT")
    if destination:
        with Path(destination).open("a") as stream:
            stream.write(json.dumps(report) + "\n")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Mixed QSA precision requires CUDA BF16")
@pytest.mark.parametrize(
    "lengths,budget",
    [
        ((1, 3, 4, 5), 8),
        ((35,), 8),
        ((36,), 8),
        ((0, 7, 259, 0, 116), 8),
        ((2051,), 512),
        ((2052,), 512),
        ((16384,), 8),
        ((16385,), 512),
        ((7, 2052, 16385), 512),
    ],
)
def check_qsa_mixed_output_and_gradients(lengths: tuple[int, ...], budget: int) -> None:
    _run_case(lengths, budget)


def _check_layout_binding() -> None:

    from relax.models.qwen3_8 import qsa_dispatch
    from relax.models.qwen3_8.ops.qsa_mixed_ops import forward

    original = qsa_dispatch.selector_forward
    selection = replace(_routes((7, 5), 8), all_selected=True)
    qsa_dispatch.selector_forward = lambda *_args, **_kwargs: selection
    try:
        indexer = SimpleNamespace(
            config=SimpleNamespace(context_parallel_size=1, qsa_indexer_loss_coeff=0), parameters=lambda: iter(())
        )
        packed = SimpleNamespace(qkv_format="thd", qsa_select_offsets_cpu=(0, 7, 12))
        bound = forward(indexer, None, None, packed, "ids")
        assert bound._relax_qsa_mixed_bounds == (0, 7, 12)
        assert not bound.all_selected, "All-short batches must run the mixed Flash backend"
        assert selection.all_selected, "Keep checkpoint-replay selections immutable"
        packed.qsa_select_offsets_cpu = (0, 7, 11)
        with pytest.raises(ValueError, match="producer"):
            forward(indexer, None, None, packed, "ids")
    finally:
        qsa_dispatch.selector_forward = original


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Mixed QSA adapter validation requires CUDA")
def check_qsa_mixed_packed_binding_preserves_dispatch() -> None:
    _check_layout_binding()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Mixed QSA precision requires CUDA BF16")
def test_qsa_mixed_in_isolated_process() -> None:
    # Keep backend configuration isolated, but reuse imports and compiled kernels
    # across all shapes. The child pytest retains individual case diagnostics.
    environment = os.environ.copy()
    environment.update(
        RELAX_QWEN38_QSA_COMMUNITY_BACKEND="mixed",
        MCORE_QSA_SPARSE_BACKEND="id_sparse",
        RELAX_QWEN38_QSA_FUSED_ATTENTION="0",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    environment.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(Path(__file__).resolve()),
            "-o",
            "python_functions=check_qsa_mixed_*",
            "-v",
            "--tb=short",
            "--durations=10",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=600,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert " skipped" not in result.stdout, output


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CuTe QSA requires a Blackwell GPU")
def test_qsa_cute_small_gqa_in_isolated_process() -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("CuTe QSA requires a Blackwell GPU")
    environment = os.environ.copy()
    environment.update(
        RELAX_QWEN38_QSA_COMMUNITY_BACKEND="mixed",
        MCORE_QSA_SPARSE_BACKEND="id_sparse",
        RELAX_QWEN38_QSA_FUSED_ATTENTION="0",
        RELAX_QWEN38_QSA_MIXED_LONG_BACKEND="cute",
        RELAX_QWEN38_QSA_MIXED_FLASH_MAX_LEN="0",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
    )
    environment.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(Path(__file__).resolve()),
            "-o",
            "python_functions=check_qsa_cute_*",
            "-v",
            "--tb=short",
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=600,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert " skipped" not in result.stdout, output


@pytest.mark.parametrize(
    "geometry,lengths,budget",
    [
        *((geometry, (7, 65), 8) for geometry in ((1, 1), (2, 1), (3, 1), (4, 1), (6, 2), (12, 1))),
        ((3, 1), (2052,), 512),
    ],
)
def check_qsa_cute_small_gqa_output_and_gradients(geometry, lengths, budget):
    _run_case(lengths, budget, geometry)


if __name__ == "__main__":
    if sys.argv[1] == "--layout-binding":
        _check_layout_binding()
    else:
        _run_case(tuple(json.loads(sys.argv[1])), int(sys.argv[2]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Mixed QSA GQA precision requires CUDA")
@pytest.mark.parametrize("geometry", [(12, 1), (6, 1), (24, 2), (3, 1)])
@pytest.mark.parametrize("lengths", [(7,), (65,), (7, 65)])
def check_qsa_mixed_parallel_geometry(geometry, lengths):
    _run_case(lengths, 8, geometry)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Mixed QSA production-budget precision requires CUDA")
@pytest.mark.parametrize("geometry", [(6, 1), (3, 1)])
@pytest.mark.parametrize("lengths", [(2052,), (16385,)])
def check_qsa_mixed_production_sparse_budget(geometry, lengths):
    _run_case(lengths, 512, geometry)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CP1 radix fallback requires CUDA")
def test_cp1_dosa_fallback_bounds_radix_queries(monkeypatch):
    from relax.models.qwen3_8.ops.qsa_cute import triton_qsa_select
    from relax.models.qwen3_8.ops.qsa_mixed_ops import selector

    monkeypatch.setenv("RELAX_QWEN38_QSA_SELECTOR_BACKEND", "dosa")
    monkeypatch.setenv("QWEN38_DOSA_VARIANT", "boundary")
    monkeypatch.setenv("RELAX_QWEN38_QSA_MIXED_LONG_BACKEND", "cute")
    monkeypatch.setattr(selector.dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(selector.dist, "get_rank", lambda group: 0)

    # One document with 256 complete blocks naturally takes the DoSA fallback.
    rows, topk = 1025, 32
    hidden = torch.zeros(rows, 1, 640, dtype=torch.bfloat16, device="cuda")
    freqs = torch.zeros(rows, 1, 1, 128, device=hidden.device)
    norm = SimpleNamespace(weight=hidden.new_zeros(128))
    indexer = SimpleNamespace(
        config=SimpleNamespace(
            context_parallel_size=1,
            qsa_indexer_loss_coeff=0,
            layernorm_zero_centered_gamma=True,
            sequence_parallel=False,
            rotary_interleaved=False,
            layernorm_epsilon=1e-6,
        ),
        pg_collection=SimpleNamespace(tp=object(), cp=object()),
        parameters=lambda: (),
        n_heads=4,
        kv_heads=1,
        head_dim=128,
        compress_ratio=4,
        token_budget=topk * 4,
        block_topk=topk,
        index_qk_proj=lambda x: (x, None),
        q_layernorm=norm,
        k_layernorm=norm,
    )
    radix = triton_qsa_select.qsa_select_topk_keys
    chunks = []

    def record(q, *args, **kwargs):
        chunks.append(len(q))
        return radix(q, *args, **kwargs)

    monkeypatch.setattr(triton_qsa_select, "qsa_select_topk_keys", record)
    actual = selector.forward(indexer, hidden, freqs, output_format="ids").selected_ids
    assert sum(chunks) == rows
    assert all(0 < chunk <= 512 for chunk in chunks)
    # Every score ties. The expected IDs are the first complete causal blocks.
    ids = torch.arange(topk, dtype=torch.int32, device=hidden.device)
    visible = (torch.arange(rows, device=hidden.device) + 1) // 4
    expected = torch.where(ids < visible[:, None], ids, -1)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_grouped_cp_routes_keep_document_offsets_and_incomplete_tails():
    from relax.models.qwen3_8.ops.qsa_mixed_ops.routes import token_routes

    # Each row contains two complete, out-of-order blocks and 510 empty slots.
    ids = torch.full((4, 512), -1, dtype=torch.int32, device="cuda")
    ids[:, 0] = 2
    ids[:, -1] = 0
    positions = torch.arange(11, 15, dtype=torch.int32, device="cuda")
    selection = SimpleNamespace(selected_ids=ids, positions=positions[None], compress_ratio=4)
    physical = positions.long() + 16
    actual = token_routes(selection, 1, 4, query_positions=physical)
    expected = torch.full((1, 4, 2051), -1, dtype=torch.int32)
    for row in range(4):
        expected[0, row, -11:-3] = torch.tensor([16, 17, 18, 19, 24, 25, 26, 27])
        expected[0, row, -3:] = torch.tensor([28 + i if i < row else -1 for i in range(3)])
    torch.testing.assert_close(actual.cpu(), expected)
