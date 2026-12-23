# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Native torch Top-K routes and CuTe prefix gradients on one Blackwell GPU.

The existing CPU prefix test extracts MCore source and cannot exercise the real
IDs dispatch or CuTe backward. Compare a real native dense-masked layer here;
wrong document offsets, a packed-router detour or lost history gradients fail.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from examples.chunkflow.adapters import qsa as adapter
from examples.chunkflow.runtime import RECOMPUTE_ATTR, UNIT_ATTR, ChunkflowRuntime
from examples.chunkflow.scheduler import build_chunks
from examples.chunkflow.test.cpu.test_unit_batch import _parent
from examples.chunkflow.test.gpu.test_cuda import _megatron_context
from examples.chunkflow.unit_batch import _rows_for_unit, slice_parent_batch
from examples.chunkflow.units import build_micro_batches, completed_groups, gen_unit_ops


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="requires one Blackwell SM10x GPU, patched MCore/TE and CuTe",
)
@pytest.mark.parametrize("keep_last_k,tied_scores,absolute_rope", [(1, False, True), (0, True, False)])
def test_qsa_native_ids_prefix_outputs_and_history_gradients(monkeypatch, keep_last_k, tied_scores, absolute_rope):
    from megatron.core.models.gpt.experimental_attention_variant_module_specs import get_qsa_module_spec_for_backend
    from megatron.core.transformer.spec_utils import build_module
    from megatron.core.transformer.transformer_config import TransformerConfig

    from relax.models.qwen3_8.ops.qsa_cute import adapter as cute

    # Isolate the real dispatch from inherited training settings, without
    # replacing any selector, attention, state or backward implementation.
    for name in (
        "FUSED_SELECTOR",
        "FUSED_ATTENTION",
        "FIXED_POOL",
        "TP_SELECTOR",
        "CPU_LAYOUT",
        "LOCAL_QUERY",
        "RECOMPUTE_REPLAY",
        "SPARSE_BLOCKMASK",
        "MIXED_PRESERVE_BITS_SELECTOR",
        "CP",
        "ROUTED_QKV",
    ):
        monkeypatch.setenv(f"RELAX_QWEN38_QSA_{name}", "0")
    monkeypatch.setenv("RELAX_QWEN38_RETAIN_QSA_ATTENTION", "0")
    monkeypatch.setenv("RELAX_QWEN38_QSA_COMMUNITY_BACKEND", "")
    monkeypatch.setenv("MCORE_QSA_SPARSE_BACKEND", "dense_masked")

    with _megatron_context() as RotaryEmbedding:
        torch.manual_seed(43)
        hidden, chunk_size = 256, 128
        config = TransformerConfig(
            num_layers=1,
            hidden_size=hidden,
            num_attention_heads=8,
            num_query_groups=1,
            kv_channels=256,
            params_dtype=torch.bfloat16,
            bf16=True,
            normalization="RMSNorm",
            layernorm_zero_centered_gamma=True,
            hidden_dropout=0,
            attention_dropout=0,
            apply_rope_fusion=False,
            gradient_accumulation_fusion=False,
            add_bias_linear=False,
            qk_layernorm=True,
            attention_output_gate=True,
            qsa_indexer_n_heads=4,
            qsa_indexer_kv_heads=1,
            qsa_indexer_head_dim=128,
            qsa_indexer_budget=32,
            qsa_indexer_compress_ratio=4,
            qsa_indexer_loss_coeff=0,
        )
        config.mrope_section = [11, 11, 10] if absolute_rope else None
        layer = build_module(get_qsa_module_spec_for_backend(config), config=config, layer_number=1).cuda().bfloat16()
        layer.indexer.requires_grad_(False)
        if tied_scores:
            with torch.no_grad():
                layer.indexer.index_qk_proj.weight[: 4 * 128].zero_()
        rope = RotaryEmbedding(256, rotary_percent=0.25)
        # Long-document history, two packed short documents and a padded tail.
        lengths = [301, 11, 13]
        parent = _parent(lengths, device="cuda")
        frequencies = rope(sum(lengths) if absolute_rope else max(lengths), packed_seq=True)
        x = torch.randn(sum(lengths), 1, hidden, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        selections = []
        hook = layer.indexer.register_forward_hook(lambda _module, _args, selection: selections.append(selection))
        expected, _ = layer(x, None, rotary_pos_emb=frequencies, packed_seq_params=parent["packed_seq_params"])
        reference_selection = selections.pop()
        # Decode the native bitset independently; no production mask/ID helper.
        columns = torch.arange(max(lengths) // 4, device="cuda")
        bits = reference_selection.selected_bits.view(sum(lengths), -1)
        reference_routes = ((bits[:, columns // 8].long() >> (columns % 8)) & 1).bool()
        dout = torch.randn_like(expected)
        # Loss only on later long-document chunks must still reach early K/V.
        dout[:chunk_size] = 0
        expected.backward(dout)
        expected_dx = x.grad.clone()
        expected_grads = {name: p.grad.clone() for name, p in layer.named_parameters() if p.requires_grad}
        assert expected_dx[:chunk_size].float().norm() > 0
        layer.zero_grad(set_to_none=True)
        x.grad = None

        monkeypatch.setenv("RELAX_QWEN38_QSA_COMMUNITY_BACKEND", "mixed")
        monkeypatch.setenv("RELAX_QWEN38_QSA_MIXED_LONG_BACKEND", "cute")
        monkeypatch.setenv("RELAX_QWEN38_QSA_SELECTOR_BACKEND", "torch")
        monkeypatch.setenv("MCORE_QSA_SPARSE_BACKEND", "id_sparse")
        layer.core_attention.sparse_backend = "id_sparse"
        adapter.validate(layer)
        runtime = ChunkflowRuntime(chunk_size)
        undo = adapter.install(layer, chunk_size, runtime)
        chunks = build_chunks(lengths, chunk_size)
        units = build_micro_batches(chunks)
        actual, pending = torch.empty_like(expected), {}
        original_sparse = cute.sparse_attention
        query_work = []

        def measured_sparse(query, key, *args, **kwargs):
            query_work.append((query.shape[1], key.shape[1]))
            return original_sparse(query, key, *args, **kwargs)

        try:
            with patch.object(cute, "sparse_attention", measured_sparse):
                for kind, uid in gen_unit_ops(units, chunks, keep_last_k):
                    unit = units[uid]
                    ranges = _rows_for_unit(parent["packed_seq_params"].cu_seqlens_q_cpu, unit)
                    indices = [i for start, end in ranges for i in range(start, end)]
                    if kind == "B":
                        pending.pop(uid).backward(dout[indices])
                        for group in completed_groups(unit):
                            runtime.release_group(group)
                        continue
                    batch = slice_parent_batch(
                        parent, unit, pad_token_id=0, args=SimpleNamespace(uses_unsplit_forward=True)
                    )
                    packed = batch["packed_seq_params"]
                    setattr(packed, UNIT_ATTR, unit)
                    setattr(packed, RECOMPUTE_ATTR, kind == "Fr")
                    with torch.set_grad_enabled(kind != "Fp"):
                        inputs = x[indices]
                        inputs = torch.cat(
                            (inputs, inputs.new_zeros(batch["tokens"].numel() - len(indices), 1, hidden))
                        )
                        unit_frequencies = frequencies
                        if absolute_rope:
                            unit_frequencies = frequencies[indices]
                            unit_frequencies = torch.cat(
                                (
                                    unit_frequencies,
                                    unit_frequencies.new_zeros(
                                        inputs.shape[0] - len(indices), *unit_frequencies.shape[1:]
                                    ),
                                )
                            )
                        output, _ = layer(inputs, None, rotary_pos_emb=unit_frequencies, packed_seq_params=packed)
                    selected = selections.pop()
                    assert selected.selected_bits is None
                    parent_cu = parent["packed_seq_params"].cu_seqlens_q_cpu
                    prefix_rows = [
                        i
                        for chunk in unit.chunks
                        for s in chunk.segments
                        for i in range(parent_cu[s.seq_id], parent_cu[s.seq_id] + s.prefix + s.length)
                    ]
                    ids = selected.selected_ids[: len(prefix_rows)]
                    routes = (ids[..., None] == columns).any(dim=1)
                    torch.testing.assert_close(routes, reference_routes[prefix_rows])
                    assert (selected.selected_ids[len(prefix_rows) :] == -1).all()
                    assert query_work[-1][0] == len(indices)
                    if kind != "Fp":
                        pending[uid] = output[: len(indices)]
                        actual[indices] = output[: len(indices)].detach()
            runtime.assert_empty("native QSA IDs backward")
            assert any(q < k for q, k in query_work)
            # BF16 CuTe and SDPA have different reduction orders. Protect the
            # established 3% prefix-layer tolerance, including early history.
            torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.03)
            torch.testing.assert_close(x.grad, expected_dx, atol=0.02, rtol=0.03)
            for name, parameter in layer.named_parameters():
                if name in expected_grads:
                    torch.testing.assert_close(parameter.grad, expected_grads[name], atol=0.03, rtol=0.03)
        finally:
            undo()
            hook.remove()
