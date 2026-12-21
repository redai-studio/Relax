# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise native QSA with producer metadata and real CPU arithmetic."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.experimental_attention_variant import qsa
from megatron.core.transformer.transformer_config import TransformerConfig

from relax.backends.megatron import qsa_layout_metadata as metadata


class _CpuProjection(torch.nn.Linear):
    def __init__(self, input_size, output_size, **kwargs):
        super().__init__(input_size, output_size, bias=False)

    def forward(self, value):
        return super().forward(value), None


class _CpuNorm(torch.nn.LayerNorm):
    def __init__(self, config, hidden_size, eps):
        super().__init__(hidden_size, eps=eps)


@pytest.fixture
def indexer(monkeypatch):
    monkeypatch.setenv("RELAX_QWEN38_QSA_CPU_LAYOUT", "0")
    monkeypatch.setenv("RELAX_QWEN38_QSA_FIXED_POOL", "0")
    monkeypatch.setenv("RELAX_QWEN38_QSA_FUSED_SELECTOR", "0")
    config = TransformerConfig(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        use_cpu_initialization=True,
        qsa_indexer_n_heads=2,
        qsa_indexer_kv_heads=1,
        qsa_indexer_head_dim=4,
        qsa_indexer_compress_ratio=2,
        qsa_indexer_budget=16,
        mrope_section=[1, 1],
    )
    # Only the external process-group boundary is replaced; no collectives are needed.
    group = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    return qsa.QSAIndexer(
        config,
        qsa.QSAIndexerSubmodules(linear_qk=_CpuProjection, q_layernorm=_CpuNorm, k_layernorm=_CpuNorm),
        layer_number=1,
        pg_collection=SimpleNamespace(tp=group, cp=group),
    )


def _packed(lengths, *, padded=False):
    boundaries = (0, *torch.tensor(lengths).cumsum(0).tolist())
    physical = torch.tensor(boundaries, dtype=torch.int32)
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=physical if not padded else torch.tensor([0, 4, 12], dtype=torch.int32),
        cu_seqlens_q_padded=physical if padded else None,
        max_seqlen_q=max(lengths),
    )
    metadata.bind_physical_layout(packed, boundaries)
    return packed


@pytest.mark.parametrize("case", ["valid", "padded", "empty_tail", "replaced", "mutated", "cpu_adapter"])
def test_native_indexer_validates_layout_once_and_preserves_routes(indexer, monkeypatch, case):
    lengths = (4, 12) if case == "padded" else (4, 8, 0) if case == "empty_tail" else (4, 8)
    packed = _packed(lengths, padded=case == "padded")
    if case == "replaced":
        packed.cu_seqlens_q = packed.cu_seqlens_q.clone()
    elif case == "mutated":
        packed.cu_seqlens_q[1] = 2
        lengths = (2, 10)
    total = sum(lengths)
    checked = Mock(wraps=metadata.get_cpu_layout)
    monkeypatch.setattr(metadata, "get_cpu_layout", checked)
    forward = indexer._relax_native_forward
    if case == "cpu_adapter":
        from relax.models.qwen3_8 import qsa_cpu_layout

        monkeypatch.setenv("RELAX_QWEN38_QSA_CPU_LAYOUT", "1")
        monkeypatch.setattr(qsa_cpu_layout, "get_cpu_layout", checked)
        forward = qsa_cpu_layout._indexer_forward.__get__(indexer)
    torch.manual_seed(42)
    selection = forward(torch.randn(total, 1, 8), torch.zeros(total, 1, 1, 4), packed)

    assert checked.call_count == 1, "Layout and pooling must reuse the same validation result"
    docs = torch.cat([torch.full((length,), i, dtype=torch.int32) for i, length in enumerate(lengths)])
    positions = torch.cat([torch.arange(length, dtype=torch.int32) for length in lengths])
    expected_bits = ((1 << ((positions + 1) // 2)) - 1).to(torch.uint8)
    torch.testing.assert_close(selection.doc_ids.flatten(), docs, rtol=0, atol=0)
    torch.testing.assert_close(selection.positions.flatten(), positions, rtol=0, atol=0)
    torch.testing.assert_close(selection.selected_bits, expected_bits, rtol=0, atol=0)
    assert selection.max_complete_blocks == max(lengths) // 2
    assert selection.all_selected


def test_stage2_layout_uses_reconstructed_boundaries_instead_of_original_hint():
    packed = _packed((2, 10))
    packed.qsa_stage2_layout_cpu = ((0, 4, 12), (4, 8))
    qsa._stage2_packed_lengths(packed, total_tokens=12, device=torch.device("cpu"))
    original_hint = metadata.get_cpu_layout(packed, 1, 12, require_enabled=False)
    assert original_hint[:2] == (2, 10)
    docs, positions, maximum = qsa._relax_native_sequence_layout(
        1, 12, packed, "cpu", stage2_max_doc_len=8, cpu_layout=original_hint
    )
    assert maximum == 8
    torch.testing.assert_close(docs, torch.tensor([[0] * 4 + [1] * 8], dtype=torch.int32))
    torch.testing.assert_close(positions, torch.tensor([list(range(4)) + list(range(8))], dtype=torch.int32))


def test_native_pooling_with_document_count_preserves_values_and_gradients(indexer):
    raw = (torch.arange(48, dtype=torch.float32).reshape(12, 4) / 16).requires_grad_()
    docs = torch.tensor([0] * 4 + [1] * 8, dtype=torch.int32)
    positions = torch.tensor(list(range(4)) + list(range(8)), dtype=torch.int32)
    pooled, _, valid = indexer._pool_keys(raw, docs, positions, 8, num_docs=2)
    expected = torch.zeros(2, 4, 4)
    for doc, start, length in [(0, 0, 4), (1, 4, 8)]:
        for block in range(length // 2):
            expected[doc, block] = raw.detach()[start + 2 * block : start + 2 * block + 2].mean(0)
    torch.testing.assert_close(pooled, expected, rtol=0, atol=0)
    assert valid.tolist() == [[True, True, False, False], [True, True, True, True]]
    pooled.sum().backward()
    torch.testing.assert_close(raw.grad, torch.full_like(raw, 0.5), rtol=0, atol=0)
