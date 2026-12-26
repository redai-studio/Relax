# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""PR7553 selection, packed coordinates and sparse metadata without CUDA."""

from __future__ import annotations

import pytest
import torch


@pytest.fixture(autouse=True)
def operator_imports(monkeypatch):
    # The optional model-registration package eagerly imports CUDA-only TE.
    # Isolate that external boundary; load and execute the real operator files.
    import importlib
    import sys
    from pathlib import Path
    from types import ModuleType, SimpleNamespace

    package = ModuleType("relax.models")
    package.__path__ = [str(Path(__file__).resolve().parents[4] / "relax/models")]
    monkeypatch.setitem(sys.modules, "relax.models", package)
    backend = ModuleType("relax.backends.megatron")
    backend.__path__ = [str(Path(__file__).resolve().parents[4] / "relax/backends/megatron")]
    monkeypatch.setitem(sys.modules, "relax.backends.megatron", backend)
    existing = set(sys.modules)
    exports = {
        "cute_qsa_attn": ("cute_tile_queries",),
        "cp": ("rotary_rows", "selector_query_plan", "restore_selected_shards"),
        "layout": ("block_metadata", "validate_bounds"),
        "selector": ("select_ids",),
        "triton_qsa": ("build_qsa_kv_tile_csr", "build_qsa_supersets"),
        "triton_qsa_select": ("qsa_cp_layout_static",),
    }
    loaded = {}
    for suffix, names in exports.items():
        module = importlib.import_module("relax.models.qwen3_8.ops.qsa_cute." + suffix)
        for name in names:
            loaded[name] = getattr(module, name)
    yield SimpleNamespace(**loaded)
    for name in set(sys.modules) - existing:
        if name.startswith(("relax.models.", "relax.backends.megatron.")):
            sys.modules.pop(name, None)


@pytest.mark.parametrize("layout,bounds", [("per_document", (0, 8, 8, 32)), ("per_sequence", (0, 3, 3, 19, 32))])
@pytest.mark.parametrize("size", [2, 4])
def test_qsa_cp_layout_reassembles_global_tokens(operator_imports, layout, bounds, size):
    operator_imports.validate_bounds(bounds, bounds[-1], size, layout)
    cu = torch.tensor(bounds)
    plans = [operator_imports.qsa_cp_layout_static(cu, bounds[-1] // size, size, rank, layout) for rank in range(size)]
    rank_major = torch.cat([plan[0] for plan in plans])
    for positions, reorder in plans:
        torch.testing.assert_close(rank_major[reorder], torch.arange(bounds[-1]))
        assert positions.unique().numel() == bounds[-1] // size
    if layout == "per_document":
        for start, end in zip(bounds, bounds[1:]):
            for rank, (positions, _) in enumerate(plans):
                half = (end - start) // (2 * size)
                owned = positions[(positions >= start) & (positions < end)]
                expected = torch.cat(
                    (
                        torch.arange(start + rank * half, start + (rank + 1) * half),
                        torch.arange(end - (rank + 1) * half, end - rank * half),
                    )
                )
                torch.testing.assert_close(owned, expected)


def test_qsa_cp_layout_rejects_misaligned_physical_documents(operator_imports):
    with pytest.raises(ValueError, match="divisible"):
        operator_imports.validate_bounds((0, 7, 16), 16, 2)
    with pytest.raises(ValueError, match="boundaries"):
        operator_imports.validate_bounds((0, 10, 8), 8)


@pytest.mark.parametrize("bounds,tp_size", [((0, 0, 16, 2072, 6192), 2), ((0, 16, 56), 4)])
def test_cp_selector_tiles_restore_ids_with_empty_owners(operator_imports, bounds, tp_size):
    torch.manual_seed(97)
    cp_size, budget = 2, 16
    rows, _ = operator_imports.qsa_cp_layout_static(
        torch.tensor(bounds), bounds[-1] // cp_size, cp_size, 1, "per_document"
    )
    plans, counts = operator_imports.selector_query_plan(bounds, cp_size, tp_size, budget)
    query = torch.randn(rows.numel(), 2, 8)
    # Tied scores exercise deterministic selection while tail tiles stay intact.
    query[::3] = 0
    expected = torch.full((rows.numel(), budget // 4), -7, dtype=torch.int32)
    shards = torch.full((tp_size, max(counts), budget // 4), -1, dtype=torch.int32)
    offset = 0
    for document, (start, end) in enumerate(zip(bounds, bounds[1:])):
        size = (end - start) // cp_size
        if plans[document]:
            keys = torch.randn((end - start) // 4, 8)
            expected[offset : offset + size] = operator_imports.select_ids(
                query[offset : offset + size], keys, rows[offset : offset + size] - start, budget // 4
            )
            for first, last, owner, target in plans[document]:
                shards[owner, target : target + last - first] = operator_imports.select_ids(
                    query[first:last], keys, rows[first:last] - start, budget // 4
                )
        offset += size
    actual = torch.full_like(expected, -7)
    operator_imports.restore_selected_shards(actual, shards, plans)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert sum(counts) == sum(
        (end - start) // cp_size for start, end in zip(bounds, bounds[1:]) if end - start > budget + 3
    )
    if tp_size == 4:
        assert counts.count(0) == 3


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("geometry", [(1, 1), (2, 1), (3, 1), (4, 1), (6, 2), (12, 1)])
def test_qsa_cute_metadata_preserves_tails_documents_and_inverse_csr(operator_imports, local, geometry):
    from relax.models.qwen3_8.ops.qsa_mixed_ops.geometry import validate_geometry

    validate_geometry("cute", *geometry, 256, 256)
    tile_queries = operator_imports.cute_tile_queries(*geometry)
    bounds = (0, 0, 1, 8, 12, 23)
    positions = torch.tensor([0, 1, 4, 7, 8, 11, 12, 18, 22]) if local else torch.arange(23)
    cu = torch.tensor(bounds)
    docs = torch.searchsorted(cu[1:], positions, right=True)
    doc_pos = positions - cu[docs]
    # Deliberately leave a hole in the complete-block IDs to test compaction.
    ids = torch.stack(
        (torch.where(doc_pos >= 3, 0, -1), torch.full_like(doc_pos, -1), torch.where(doc_pos >= 7, 1, -1)), -1
    )[None].int()
    meta = operator_imports.block_metadata(ids, bounds, positions)
    superset = operator_imports.build_qsa_supersets(
        meta.indices, meta.counts, meta.bases, meta.ends, meta.bases.numel(), tile_queries
    )
    csr = operator_imports.build_qsa_kv_tile_csr(meta.indices, meta.counts, meta.bases.numel(), 4)
    for row, (absolute, relative, doc) in enumerate(zip(positions.tolist(), doc_pos.tolist(), docs.tolist())):
        expected = set()
        for block in ids[0, row].tolist():
            if block >= 0:
                expected.update(range(bounds[doc] + block * 4, bounds[doc] + block * 4 + 4))
        expected.update(range(bounds[doc] + (relative + 1) // 4 * 4, absolute + 1))
        actual = set()
        tile = row // tile_queries
        for entry in range(int(superset.tile_offsets[tile]), int(superset.tile_offsets[tile + 1])):
            if superset.membership[entry, row % tile_queries]:
                actual.update(
                    range(int(superset.entry_base[entry]), min(int(superset.entry_end[entry]), absolute + 1))
                )
        assert actual == expected
        selected_blocks = meta.indices[0, row, : meta.counts[0, row]].tolist()
        inverse_blocks = []
        for tile in range(csr.n_tiles):
            for entry in range(int(csr.tile_offsets[tile]), int(csr.tile_offsets[tile + 1])):
                if int(csr.entry_query[entry]) == row:
                    inverse_blocks.extend(
                        tile * 4 + bit for bit in range(4) if int(csr.entry_bits[entry]) & (1 << bit)
                    )
        assert set(inverse_blocks) == set(selected_blocks)


def test_qsa_radix_contract_ties_causality_and_empty_history(operator_imports):
    query = torch.zeros(5, 4, 128)
    keys = torch.zeros(7, 128)
    positions = torch.tensor([0, 2, 3, 7, 23])
    selected = operator_imports.select_ids(query, keys, positions, 3)
    torch.testing.assert_close(
        selected, torch.tensor([[-1, -1, -1], [-1, -1, -1], [0, -1, -1], [0, 1, -1], [0, 1, 2]], dtype=torch.int32)
    )
    assert (operator_imports.select_ids(query, keys[:0], positions, 3) == -1).all()


def test_qsa_rotary_coordinates_distinguish_text_reset_and_absolute_multimodal(operator_imports):
    freqs = torch.arange(32, dtype=torch.float32).view(32, 1, 1, 1)
    physical = torch.tensor([0, 3, 12, 15, 16, 19, 28, 31])
    relative = physical % 16
    torch.testing.assert_close(
        operator_imports.rotary_rows(freqs, physical, relative, absolute=True).flatten(), physical.float()
    )
    torch.testing.assert_close(
        operator_imports.rotary_rows(freqs, physical, relative, absolute=False).flatten(), relative.float()
    )


@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize(
    "selector_backend,variant,expected_impl",
    [("radix", "boundary", "auto"), ("dosa", "interval", "dosa"), ("dosa", "boundary", "dosa-set")],
)
def test_qsa_cp_selector_projects_pools_and_rotates_in_global_document_order(
    operator_imports, monkeypatch, absolute, selector_backend, variant, expected_impl
):
    import importlib
    from types import SimpleNamespace

    from megatron.core.models.common.embeddings import rope_utils

    cp = importlib.import_module("relax.models.qwen3_8.ops.qsa_cute.cp")
    # Load QSA with its real dependencies before isolating the rotary boundary.
    importlib.import_module("megatron.core.transformer.experimental_attention_variant.qsa")
    # A coordinate-sensitive rotary boundary exposes local/global table mistakes.
    rope = lambda tensor, freqs, **kwargs: tensor + freqs
    monkeypatch.setattr(rope_utils, "_apply_rotary_pos_emb_bshd", rope)
    monkeypatch.setenv("RELAX_QWEN38_QSA_SELECTOR_BACKEND", selector_backend)
    monkeypatch.setenv("QWEN38_DOSA_VARIANT", variant)
    select_ids = cp.select_ids
    implementations = []

    def observe_selection(q, keys, positions, budget, impl):
        implementations.append(impl)
        return select_ids(q, keys, positions, budget, impl=impl)

    monkeypatch.setattr(cp, "select_ids", observe_selection)
    torch.manual_seed(17)
    hidden = torch.randn(32, 1, 12)
    freqs = torch.arange(32).float().view(32, 1, 1, 1) * 0.01
    cp_group, tp_group = object(), object()
    monkeypatch.setattr(cp.dist, "get_world_size", lambda group: 2 if group is cp_group else 1)
    owner = SimpleNamespace(
        config=SimpleNamespace(
            qsa_indexer_loss_coeff=0, sequence_parallel=False, mrope_section=[1] if absolute else None
        ),
        parameters=lambda: [],
        compress_ratio=4,
        kv_heads=1,
        token_budget=4,
        block_topk=1,
        pg_collection=SimpleNamespace(cp=cp_group, tp=tp_group),
        n_heads=2,
        head_dim=4,
        rotary_interleaved=False,
        index_qk_proj=lambda value: (value, None),
        q_layernorm=torch.nn.LayerNorm(4),
        k_layernorm=torch.nn.LayerNorm(4),
    )
    packed = SimpleNamespace(qkv_format="thd", cp_partition_mode="zigzag", qsa_select_offsets_cpu=(0, 8, 32))
    expected = []
    for start, end in ((0, 8), (8, 32)):
        q = owner.q_layernorm(hidden[start:end, 0, :8].reshape(-1, 2, 4))
        k = owner.k_layernorm(hidden[start:end, 0, 8:].reshape(-1, 4, 4).mean(1))
        q = q + freqs[(start if absolute else 0) : (end if absolute else end - start), 0]
        k = k + freqs[torch.arange(0, end - start, 4) + (start if absolute else 0), 0, 0]
        scores = torch.einsum("qhd,kd->qhk", q, k).relu().sum(1)
        valid = torch.arange(k.shape[0])[None] < (torch.arange(end - start)[:, None] + 1) // 4
        ids = scores.masked_fill(~valid, -torch.inf).argsort(dim=-1, descending=True, stable=True)[:, :1]
        expected.append(torch.where(valid.gather(1, ids), ids, -1).int())
    expected = torch.cat(expected)
    for rank in (0, 1):
        rows, _ = operator_imports.qsa_cp_layout_static(torch.tensor([0, 8, 32]), 16, 2, rank, "per_document")
        monkeypatch.setattr(cp.dist, "get_rank", lambda group, rank=rank: rank)
        monkeypatch.setattr(
            cp, "gather_sequence", lambda value, group, reorder: freqs if value.ndim == 4 else hidden[:, 0, 8:]
        )
        selected = cp.forward(owner, hidden[rows], freqs[rows] if absolute else freqs, packed)
        torch.testing.assert_close(selected.selected_ids, expected[rows])
        torch.testing.assert_close(selected._relax_qsa_query_positions, rows)
    assert implementations == [expected_impl] * 4


def test_qsa_cp_rejects_dynamic_groups_before_collectives(operator_imports):
    import importlib
    from types import SimpleNamespace

    cp = importlib.import_module("relax.models.qwen3_8.ops.qsa_cute.cp")
    with pytest.raises(NotImplementedError, match="static CP"):
        cp.producer_bounds(SimpleNamespace(local_cp_size=1), 16, 2)


@pytest.mark.parametrize("unsupported_group", [0, 129])
def test_qsa_cute_rejects_unsupported_group_before_kernel_import(operator_imports, unsupported_group):
    from relax.models.qwen3_8.ops.qsa_mixed_ops.geometry import validate_geometry

    validate_geometry("cute", 12, 1, 256, 256)
    validate_geometry("cute", 6, 1, 256, 256)
    with pytest.raises(NotImplementedError, match="positive" if unsupported_group == 0 else "membership"):
        validate_geometry("cute", unsupported_group, 1, 256, 256)


@pytest.mark.parametrize("bound_layout", [False, True])
def test_mtp_physical_offsets_preserve_qsa_cp_producer_contract(operator_imports, bound_layout):
    """Execute Bridge helpers without importing unrelated CUDA model classes.

    Earlier packing/head tests never crossed MTP's packed-parameter copy. Both
    producer contracts must survive that copy; this runs only CPU tensors.
    """
    import __future__

    import ast
    import importlib.util
    from copy import copy
    from dataclasses import dataclass, replace
    from pathlib import Path

    from relax.backends.megatron.qsa_layout_metadata import bind_physical_layout, valid_physical_layout
    from relax.models.qwen3_8.ops.qsa_cute.cp import producer_bounds

    spec = importlib.util.find_spec("megatron")
    if spec is None:
        pytest.skip("requires the patched Megatron Bridge source")
    roots = [Path(path) for path in spec.submodule_search_locations]
    bridge = next((path / "bridge" for path in roots if (path / "bridge").is_dir()), None)
    if bridge is None:
        pytest.skip("requires the patched Megatron Bridge source")
    namespace = {"copy": copy, "replace": replace}
    for path, name in (
        (bridge / "training/utils/packed_seq_utils.py", "get_packed_seq_q_cu_seqlens"),
        (bridge / "models/qwen_vl/modelling_qwen3_vl/text_model.py", "_get_mtp_packed_seq_params"),
    ):
        # Execute the installed production function bodies, not an AST/text assertion
        # or a rewritten implementation. The omitted classes import CUDA-only TE.
        tree = ast.parse(path.read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
        code = ast.Module(body=[function], type_ignores=[])
        exec(compile(code, str(path), "exec", flags=__future__.annotations.compiler_flag), namespace)

    @dataclass
    class PackedFixture:
        cu_seqlens_q: torch.Tensor
        cu_seqlens_kv: torch.Tensor
        cu_seqlens_q_padded: torch.Tensor
        cu_seqlens_kv_padded: torch.Tensor
        qkv_format: str = "thd"

    logical = torch.tensor([0, 5, 24], dtype=torch.int32)
    physical = torch.tensor([0, 8, 32], dtype=torch.int32)
    original = PackedFixture(logical, logical, physical, physical)
    original.cp_partition_mode = "zigzag"
    original.qsa_select_offsets_cpu = (0, 8, 32)
    if bound_layout:
        bind_physical_layout(original, (0, 8, 32))
    result = namespace["_get_mtp_packed_seq_params"](original)
    assert result is not original
    assert original.cu_seqlens_q is logical and original.cu_seqlens_kv is logical
    assert result.cu_seqlens_q is physical and result.cu_seqlens_kv is physical
    assert producer_bounds(result, 32, 2) == (0, 8, 32)
    assert result.cp_partition_mode == "zigzag"
    if bound_layout:
        assert valid_physical_layout(result) == valid_physical_layout(original)


@pytest.mark.parametrize("value,expected", [(None, False), (" TrUe ", True), ("off", False)])
def test_qsa_profile_range_uses_registered_boolean(monkeypatch, value, expected):
    from relax.models.qwen3_8.ops.qsa_cute.profiling import profile_range

    if value is None:
        monkeypatch.delenv("RELAX_QWEN38_RECORD_FUNCTION_TAGS", raising=False)
    else:
        monkeypatch.setenv("RELAX_QWEN38_RECORD_FUNCTION_TAGS", value)
    with (
        torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile,
        profile_range("boolean-regression"),
    ):
        torch.zeros(1)
    assert ("QSA/boolean-regression" in {event.key for event in profile.key_averages()}) == expected


def test_qsa_cp_core_forward_caches_cute_metadata_and_superset_per_checkpoint(operator_imports, monkeypatch):
    import importlib
    from types import SimpleNamespace

    qsa_cp = importlib.import_module("relax.models.qwen3_8.qsa_cp")
    cp = importlib.import_module("relax.models.qwen3_8.ops.qsa_cute.cp")
    adapter = importlib.import_module("relax.models.qwen3_8.ops.qsa_cute.adapter")
    cute_op = importlib.import_module("relax.models.qwen3_8.ops.qsa_cute.cute_qsa_attn")

    class _CudaFacade(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    real_block_metadata = adapter.block_metadata
    real_superset_builder = cute_op._superset_builder
    meta_calls = 0
    superset_calls = 0
    captured = []

    def spy_block_metadata(ids_arg, *args, **kwargs):
        nonlocal meta_calls
        meta_calls += 1
        return real_block_metadata(ids_arg.as_subclass(torch.Tensor), *args, **kwargs)

    def spy_superset_builder(static_shapes: bool, tile_queries: int):
        builder = real_superset_builder(static_shapes, tile_queries)

        def _wrapped(*args, **kwargs):
            nonlocal superset_calls
            superset_calls += 1
            return builder(*args, **kwargs)

        return _wrapped

    def fake_apply(q, k, v, q_pos, ss, kv_csr, block_bases, block_ends, scale, bq):
        captured.append((ss, q_pos, block_bases, block_ends))
        return q

    def run_native_checkpoint(ctx, fn, distribute_saved_activations, *args):
        out = fn(*args)
        recomputed = fn(*args)
        return out, recomputed

    cp_group = object()
    monkeypatch.setattr(
        qsa_cp.tp_random.CheckpointFunction, "_relax_native_forward", run_native_checkpoint, raising=False
    )
    monkeypatch.setattr(cp.dist, "get_world_size", lambda group: 2 if group is cp_group else 1)
    monkeypatch.setattr(cp, "gather_sequence", lambda kv, group, reorder: torch.cat((kv, kv), dim=0))
    monkeypatch.setattr(adapter, "block_metadata", spy_block_metadata)
    monkeypatch.setattr(cute_op, "_superset_builder", spy_superset_builder)
    monkeypatch.setattr(cute_op.QSASparseAttnFunction, "apply", staticmethod(fake_apply))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (10, 0))

    query = torch.zeros((4, 4, 256), dtype=torch.bfloat16).as_subclass(_CudaFacade)
    key = torch.zeros((4, 2, 256), dtype=torch.bfloat16).as_subclass(_CudaFacade)
    value = torch.zeros((4, 2, 256), dtype=torch.bfloat16).as_subclass(_CudaFacade)
    selection = SimpleNamespace(
        selected_ids=torch.tensor([[0, -1], [0, -1], [0, -1], [0, 1]], dtype=torch.int32).as_subclass(_CudaFacade),
        _relax_qsa_mixed_bounds=(0, 8),
        _relax_qsa_query_positions=torch.arange(4, dtype=torch.int64),
        _relax_qsa_key_reorder=torch.arange(8, dtype=torch.int64),
    )
    packed = SimpleNamespace(qkv_format="thd")
    owner = SimpleNamespace(pg_collection=SimpleNamespace(cp=cp_group), softmax_scale=0.125)

    def forward(q_in, k_in, v_in):
        return cp.core_forward(owner, q_in, k_in, v_in, selection, packed)

    out1, recomputed1 = qsa_cp._checkpoint_forward(SimpleNamespace(), forward, False, query, key, value)
    assert out1.shape == (4, 1024) and recomputed1.shape == (4, 1024)
    assert meta_calls == 1 and superset_calls == 1
    for field in ("tile_offsets", "entry_base", "entry_end", "membership"):
        first_tensor = getattr(captured[0][0], field)
        replay_tensor = getattr(captured[1][0], field)
        assert first_tensor.untyped_storage().data_ptr() == replay_tensor.untyped_storage().data_ptr()
        torch.testing.assert_close(first_tensor, replay_tensor)
    for idx in (1, 2, 3):
        torch.testing.assert_close(captured[0][idx], captured[1][idx])

    qsa_cp._checkpoint_forward(SimpleNamespace(), forward, False, query, key, value)
    assert meta_calls == 2 and superset_calls == 2
    for field in ("tile_offsets", "entry_base", "entry_end", "membership"):
        first_tensor = getattr(captured[2][0], field)
        replay_tensor = getattr(captured[3][0], field)
        assert first_tensor.untyped_storage().data_ptr() == replay_tensor.untyped_storage().data_ptr()
    assert qsa_cp._active_tape.get() is None

    forward(query, key, value)
    forward(query, key, value)
    assert meta_calls == 4 and superset_calls == 4
