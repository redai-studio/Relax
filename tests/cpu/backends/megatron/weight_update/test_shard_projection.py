# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron.weight_update.delta_weight_sync.projection import (
    McoreParamExport,
    ShardSpec,
    _local_hf_ranges,
    _local_hf_views,
    build_export_index,
    mcore_hf_delta_entry,
)
from relax.distributed.delta_weight_sync.sparse_gather import shard_delta_indices


mappings = pytest.importorskip("megatron.bridge.models.conversion.param_mapping", exc_type=ImportError)


@pytest.mark.parametrize("numeric_override", [False, True])
def test_native_dsv4_postprocess_contract_reaches_export_index(tmp_path, monkeypatch, numeric_override):
    from megatron.bridge.models.deepseek.deepseek_v4_bridge import DeepSeekV4Bridge
    from megatron.core import parallel_state as mpu

    from relax.backends.megatron.weight_update.bridge_converter import BridgeConverter

    if not hasattr(DeepSeekV4Bridge, "hf_export_preserves_tensor_bits"):
        pytest.skip("requires the native Megatron export-identity patch")

    class NumericExport(DeepSeekV4Bridge):
        def maybe_modify_converted_hf_weight(self, task, weights, state):
            return {name: value + 1 for name, value in weights.items()}

    name, gate, up = "decoder.linear_fc1.weight", "model.gate.weight", "model.up.weight"
    mapping = mappings.GatedMLPMapping(name, gate, up)
    before = torch.zeros((4, 2), dtype=torch.bfloat16)
    after = before.clone()
    after[0, 0], after[2, 0] = 2**-10, 1
    task = SimpleNamespace(
        mapping=mapping, param_weight=after, global_param_name=name, megatron_module=None, weight_dtype=None
    )
    converter = BridgeConverter(
        SimpleNamespace(
            memory_weight_sync_config={"type": "delta_sharded"}, fully_async=True, hybrid=False, bf16=True
        ),
        [],
        None,
    )
    converter._bridge_task_map = {name: task}
    converter._bind_model_export_hook(
        SimpleNamespace(
            _model_bridge=NumericExport() if numeric_override else DeepSeekV4Bridge(),
            hf_pretrained=SimpleNamespace(state={gate: None, up: None}),
        )
    )

    def postprocess(name, outputs):
        return dict(converter.postprocess_hf_outputs(name, outputs))

    expected = postprocess(name, mapping.megatron_to_hf(after, None))
    schema = {key: (tuple(value.shape), value.dtype) for key, value in expected.items()}
    torch.distributed.init_process_group("gloo", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1)
    try:
        group = torch.distributed.group.WORLD
        monkeypatch.setattr(mpu, "get_pipeline_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: group)
        [rec] = build_export_index(
            SimpleNamespace(get_conversion_tasks=lambda _: [task]),
            [],
            {},
            metadata_group=group,
            postprocess=postprocess,
            postprocess_preserves_bits=converter.local_hf_postprocess_preserves_bits,
            native_schema=schema,
        )
        assert (rec.local_hf_ranges is not None) is not numeric_override
        indices, values = shard_delta_indices(after.view(-1), before.view(-1), 0)
        _, _, counts, positions, values = mcore_hf_delta_entry(rec, 0, indices, values, {}, previous_shard=before)
        assert counts.tolist() == ([0, 1] if numeric_override else [1, 1])
        baseline = postprocess(name, mapping.megatron_to_hf(before, None))
        offset = 0
        for (key, _), count in zip(rec.slots, counts.tolist(), strict=True):
            baseline[key].reshape(-1)[positions[offset : offset + count].long()] = values[offset : offset + count]
            assert torch.equal(baseline[key].view(torch.int16), expected[key].view(torch.int16))
            offset += count
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("native_view", [False, True])
def test_nan_probe_drops_a_real_nan_after_raw_bit_diff(native_view, monkeypatch):
    """The fixed upstream probe uses the same NaN encoding for a hole and a
    real changed NaN."""
    name = "model.weight"
    before = torch.tensor([0x3F80, 0x7FC1, 0, 0x4000], dtype=torch.int16).view(torch.bfloat16)
    after = torch.tensor([0x7FC3, 0x7FC2, -32768, 0x4000], dtype=torch.int16).view(torch.bfloat16)
    local_idx, local_vals = shard_delta_indices(after, before, 0)
    assert local_idx.tolist() == [0, 1, 2]
    assert local_vals.view(torch.int16).tolist() == [0x7FC3, 0x7FC2, -32768]

    mapping = mappings.DirectMapping("weight", name)
    rec = McoreParamExport("weight", after, ShardSpec(tuple(after.shape)), mapping, None, [(name, tuple(after.shape))])
    if native_view:
        rec.local_hf_views = _local_hf_views(mapping, "weight")
        rec.local_hf_ranges = _local_hf_ranges(rec, rec.slots, {name: ((4,), torch.bfloat16)})
        assert rec.local_hf_ranges is not None

        def no_dense_probe(*args):
            pytest.fail("canonical sparse projection must not allocate a dense NaN probe")

        monkeypatch.setattr(
            "relax.backends.megatron.weight_update.delta_weight_sync.projection._probe_outputs", no_dense_probe
        )
    slots, dtype, counts, positions, values = mcore_hf_delta_entry(rec, 0, local_idx, local_vals, {})
    assert slots == [(name, (4,))] and dtype == "bfloat16"
    assert counts.tolist() == [1] and positions.tolist() == [2]
    assert values.view(torch.int16).tolist() == [-32768]


def test_native_gate_up_sparse_projection_matches_probe_with_ep_union_slots(monkeypatch):
    mapping = mappings.GatedMLPMapping("source", "gate", "up")
    before = torch.ones((4, 3), dtype=torch.bfloat16)
    after = before.clone()
    after.view(-1)[[0, 5, 6, 7, 11]] = torch.tensor([-0.0, float("inf"), 3, 0, float("nan")]).bfloat16()
    local_slots = [("gate", (2, 3)), ("up", (2, 3))]
    rec = McoreParamExport(
        "source",
        after,
        ShardSpec((4, 3)),
        mapping,
        None,
        [("other_expert", (2, 3)), *reversed(local_slots)],
        local_hf_views=_local_hf_views(mapping, "source"),
    )
    indices, changed = shard_delta_indices(after.view(-1), before.view(-1), 0)
    reference = mcore_hf_delta_entry(rec, 0, indices, changed, {})
    rec.local_hf_ranges = _local_hf_ranges(
        rec, local_slots, {name: (shape, torch.bfloat16) for name, shape in rec.slots}
    )
    assert rec.local_hf_ranges is not None

    def no_dense_probe(*args):
        pytest.fail("canonical sparse projection must not allocate a dense NaN probe")

    monkeypatch.setattr(
        "relax.backends.megatron.weight_update.delta_weight_sync.projection._probe_outputs", no_dense_probe
    )
    actual = mcore_hf_delta_entry(rec, 0, indices, changed, {}, previous_shard=before)
    assert actual[:2] == (rec.slots, "bfloat16")
    for result, expected in zip(actual[2:], reference[2:], strict=True):
        assert torch.equal(result.view(torch.int16), expected.view(torch.int16))
    assert actual[2].tolist() == [0, 2, 2]
    assert actual[3].tolist() == [0, 1, 0, 5]
    assert actual[4].view(torch.int16).tolist() == [0x4040, 0, -32768, 0x7F80]


@pytest.mark.parametrize("unsupported", ["tp", "cast", "crop", "grouped", "split_columns"])
def test_native_view_geometry_keeps_unsupported_exports_on_probe(unsupported, monkeypatch):
    class ColumnSplit(mappings.DirectMapping):
        def local_hf_param_specs(self, name):
            return (mappings.LocalHFParamSpec(self.hf_param, 1, 0, 2),)

    mapping = (
        ColumnSplit("source", "view") if unsupported == "split_columns" else mappings.DirectMapping("source", "view")
    )
    if unsupported == "tp":
        monkeypatch.setattr(mappings, "get_pg_size", lambda group: 2)
    if unsupported == "grouped":
        mapping.is_grouped_export = True
    param = torch.ones((4, 2), dtype=torch.bfloat16)
    rec = McoreParamExport(
        "source", param, ShardSpec((4, 2)), mapping, None, local_hf_views=_local_hf_views(mapping, "source")
    )
    shape = (3, 2) if unsupported == "crop" else (4, 2)
    dtype = torch.float32 if unsupported == "cast" else torch.bfloat16
    assert _local_hf_ranges(rec, [("view", shape)], {"view": (shape, dtype)}) is None


def test_numeric_bridge_projection_omits_changes_rounded_back_to_the_confirmed_hf_word():
    class Layout(mappings.DirectMapping):
        def local_hf_param_specs(self, name):
            return (SimpleNamespace(name=self.hf_param),)

    class Offset(Layout):
        def megatron_to_hf(self, weight, module):
            return {self.hf_param: weight + 1}

    name = "model.weight"
    mapping = Offset("source", name)
    assert _local_hf_views(Layout("source", name), "source") == {name}
    assert not _local_hf_views(mapping, "source")
    before = torch.zeros(3, dtype=torch.bfloat16)
    after = torch.tensor([2**-10, 2**-7, 0], dtype=torch.bfloat16)
    local_idx, local_vals = shard_delta_indices(after, before, 0)
    assert local_idx.tolist() == [0, 1]
    rec = McoreParamExport("source", after, ShardSpec((3,)), mapping, None, [(name, (3,))])
    rec.local_hf_views = _local_hf_views(mapping, "source")
    assert _local_hf_ranges(rec, rec.slots, {name: ((3,), torch.bfloat16)}) is None
    _, _, counts, positions, values = mcore_hf_delta_entry(
        rec, 0, local_idx, local_vals, {}, previous_shard=before, wire_dtype=torch.bfloat16
    )
    assert counts.tolist() == [1] and positions.tolist() == [1]
    expected = mapping.megatron_to_hf(after, None)[name]
    assert values.view(torch.int16).tolist() == expected[1:2].view(torch.int16).tolist()


def test_native_wire_cast_preserves_only_changed_words_including_signed_zero_and_old_nan():
    name = "model.weight"
    before = torch.tensor([1.001, 1.001, float("nan"), 0.0, 3.0])
    after = torch.tensor([1.002, 1.016, 2.0, -0.0, float("nan")])
    rec = McoreParamExport(
        "source",
        after,
        ShardSpec((5,)),
        mappings.DirectMapping("source", name),
        None,
        [(name, (5,))],
        local_hf_views=frozenset({name}),
    )
    local_idx, local_vals = shard_delta_indices(after, before, 0)
    _, dtype, counts, positions, values = mcore_hf_delta_entry(
        rec, 0, local_idx, local_vals, {}, previous_shard=before, wire_dtype=torch.bfloat16
    )
    assert dtype == "bfloat16" and counts.tolist() == [3]
    assert positions.tolist() == [1, 2, 3]
    assert values.view(torch.int16).tolist() == after[[1, 2, 3]].bfloat16().view(torch.int16).tolist()


def test_only_named_native_views_bypass_comparison_in_a_mixed_output_mapping():
    class Mixed(mappings.DirectMapping):
        def local_hf_param_specs(self, name):
            return (SimpleNamespace(name="view"),)

        def megatron_to_hf(self, weight, module):
            return {"view": weight[:2], "offset": weight[2:] + 1}

    before = torch.zeros(4, dtype=torch.bfloat16)
    after = torch.tensor([0, 2**-10, 2**-10, 2**-7], dtype=torch.bfloat16)
    mapping = Mixed("source", "view")
    rec = McoreParamExport(
        "source",
        after,
        ShardSpec((4,)),
        mapping,
        None,
        [("view", (2,)), ("offset", (2,))],
        local_hf_views=_local_hf_views(mapping, "source"),
    )
    assert _local_hf_ranges(rec, rec.slots, {name: (shape, torch.bfloat16) for name, shape in rec.slots}) is None
    indices, changed = shard_delta_indices(after, before, 0)
    _, _, counts, positions, values = mcore_hf_delta_entry(
        rec, 0, indices, changed, {}, previous_shard=before, wire_dtype=torch.bfloat16
    )
    expected = mapping.megatron_to_hf(after, None)
    assert counts.tolist() == [1, 1] and positions.tolist() == [1, 1]
    assert torch.equal(
        values.view(torch.int16), torch.stack([expected["view"][1], expected["offset"][1]]).view(torch.int16)
    )
