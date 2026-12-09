# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Reconstruct known global GDN tensors from real TP-local component shards."""

from types import SimpleNamespace

import pytest
import torch


pytest.importorskip("megatron.core", reason="TP gather tests require Megatron Core", exc_type=ImportError)


@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("async_mode", [False, True])
def test_gather_preserves_gdn_glu_and_replicated_layouts(tp, wrapped, async_mode, monkeypatch):
    from relax.backends.megatron.weight_update import common

    inputs, sources, expected, split_sizes = [], {}, [], {}
    specs = [
        ("self_attention.conv1d.weight", (2, 2, 4), (1, 4)),
        ("self_attention.in_proj.weight", (2, 2, 4, 4, 1, 1), (3,)),
        ("mlp.linear_fc1.weight", (3, 3), (2,)),
    ]
    for parameter_index, (suffix, sizes, rest) in enumerate(specs):
        name = "decoder.layers.0." + suffix
        components = []
        for component, size in enumerate(sizes):
            shape = (size * tp, *rest)
            values = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape)
            components.append((values + 1000 * component + 10000 * parameter_index).to(torch.bfloat16))
        shards = [
            torch.cat([component.chunk(tp, dim=0)[rank] for component in components], dim=0) for rank in range(tp)
        ]
        param = shards[0].clone()
        param.tensor_model_parallel = True
        # Ascend can report non-row metadata for a GDN weight when TP=1.
        param.partition_dim = -1 if tp == 1 and "self_attention" in name else 0
        param.partition_stride = 2 if "linear_fc1" in name else 1
        full_name = name.replace(".weight", ".to_wrap.weight") if wrapped else name
        inputs.append((SimpleNamespace(name=full_name), param))
        sources[param.data_ptr()] = shards
        expected.append(torch.cat(components, dim=0))
        if "self_attention" in name:
            split_sizes[name] = sizes
    replicated = torch.tensor([7, 11], dtype=torch.bfloat16)
    replicated.tensor_model_parallel = False
    inputs.append((SimpleNamespace(name="replicated.weight"), replicated))
    expected.append(replicated)
    pending, waited = [], []

    def all_gather(outputs, param, *, group, async_op):
        assert group == "tp" and async_op == async_mode
        shards = sources[param.data_ptr()]
        pending.append(outputs)

        def wait():
            if async_mode:
                assert len(pending) == 3, "Every gather must launch before waiting"
            for out, source in zip(outputs, shards, strict=True):
                out.copy_(source)
            waited.append(True)

        if async_mode:
            return SimpleNamespace(wait=wait)
        wait()
        return None

    monkeypatch.setattr(common.dist, "all_gather", all_gather)
    monkeypatch.setattr(
        common,
        "mpu",
        SimpleNamespace(get_tensor_model_parallel_world_size=lambda: tp, get_tensor_model_parallel_group=lambda: "tp"),
    )
    if async_mode:
        result = common.all_gather_params_async(inputs, gdn_split_sizes=split_sizes)
    else:
        config = SimpleNamespace(
            linear_key_head_dim=2, linear_value_head_dim=4, linear_num_key_heads=tp, linear_num_value_heads=tp
        )
        monkeypatch.setattr(common, "get_hf_config", lambda path: SimpleNamespace(text_config=config))
        result = [
            common.all_gather_param(SimpleNamespace(hf_checkpoint="test"), info.name, param) for info, param in inputs
        ]
    assert len(waited) == (3 if tp > 1 else 0)
    assert len(result) == len(expected)
    assert all(
        torch.equal(actual.view(torch.uint8), target.view(torch.uint8))
        for actual, target in zip(result, expected, strict=True)
    )
    if tp == 1:
        assert all(actual.data_ptr() != param.data_ptr() for actual, (_, param) in zip(result[:-1], inputs[:-1]))
    assert result[-1].data_ptr() == replicated.data_ptr()


@pytest.mark.parametrize("strided", [False, True])
def test_tp1_gather_without_partition_stride_returns_contiguous_local_weight(monkeypatch, strided):
    from relax.backends.megatron.weight_update import common

    source = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3).requires_grad_()
    if strided:
        source = source.T
    source.tensor_model_parallel = True
    source.partition_dim = 0
    monkeypatch.setattr(common.mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(common.mpu, "get_tensor_model_parallel_group", lambda: "tp")
    name = "embedding.word_embeddings.weight"
    single = common.all_gather_param(None, name, source)
    (batched,) = common.all_gather_params_async([(SimpleNamespace(name=name), source)])
    for output in (single, batched):
        assert torch.equal(output, source) and output.is_contiguous() and not output.requires_grad
        assert (output.data_ptr() == source.data_ptr()) == (not strided)


def test_tp2_gather_without_partition_stride_preserves_row_order(monkeypatch):
    from relax.backends.megatron.weight_update import common

    expected = torch.arange(12, dtype=torch.bfloat16).reshape(4, 3)
    local_shard, peer_shard = expected.chunk(2, dim=0)
    local_shard.tensor_model_parallel = True
    local_shard.partition_dim = 0
    monkeypatch.setattr(common.mpu, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(common.mpu, "get_tensor_model_parallel_group", lambda: "tp")

    def all_gather_into_tensor(output, source, *, group, async_op):
        assert group == "tp" and not async_op
        first, second = output.chunk(2, dim=0)
        first.copy_(source)
        second.copy_(peer_shard)

    monkeypatch.setattr(common.dist, "all_gather_into_tensor", all_gather_into_tensor)
    result = common.all_gather_param(None, "embedding.word_embeddings.weight", local_shard)
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("kind", ["replicated", "duplicated", "buffer"])
def test_non_sharded_gdn_named_tensor_needs_no_gdn_config(monkeypatch, kind):
    from relax.backends.megatron.weight_update import common

    tensor = torch.ones(4)
    if kind != "buffer":
        tensor.tensor_model_parallel = kind == "duplicated"
        tensor.parallel_mode = "duplicated" if kind == "duplicated" else None
    monkeypatch.setattr(common, "get_hf_config", lambda *a: pytest.fail("unneeded config lookup"))
    actual = common.all_gather_param(SimpleNamespace(), "decoder.layers.0.self_attention.in_proj.weight", tensor)
    assert actual.data_ptr() == tensor.data_ptr()


def test_gather_restores_flash_kda_components(monkeypatch):
    from relax.backends.megatron.weight_update import common

    components = [torch.arange(8).reshape(8, 1) + base for base in (0, 100, 200)]
    shards = [torch.cat([tensor.chunk(2)[rank] for tensor in components]) for rank in range(2)]
    param = shards[0]
    param.tensor_model_parallel = True
    param.partition_dim = 0
    param.partition_stride = 1
    config = SimpleNamespace(
        model_type="glm5_next_text",
        linear_attn_config={"num_heads": 4, "head_dim": 2},
    )
    monkeypatch.setattr(common, "get_hf_config", lambda _path: SimpleNamespace(text_config=config))
    monkeypatch.setattr(common.mpu, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(common.mpu, "get_tensor_model_parallel_group", lambda: None)

    def all_gather(outputs, _param, *, group, async_op):
        for output, shard in zip(outputs, shards, strict=True):
            output.copy_(shard)

    monkeypatch.setattr(common.dist, "all_gather", all_gather)
    full = common.all_gather_param(
        SimpleNamespace(hf_checkpoint="unused"), "decoder.layers.0.inner_layer.self_attention.in_proj.weight", param
    )
    torch.testing.assert_close(full, torch.cat(components))


@pytest.mark.parametrize(
    "name",
    [
        "decoder.layers.0.mlp.linear_fc1.weight",
        "decoder.layers.0.mlp.linear_fc2.weight",
        "decoder.layers.0.mlp.experts.linear_fc1.weight0",
        "decoder.layers.0.mlp.experts.linear_fc2.weight0",
        "vision_model.decoder.layers.0.mlp.linear_fc1.weight",
        "vision_model.decoder.layers.0.mlp.linear_fc2.weight",
    ],
)
@pytest.mark.parametrize("strided", [False, True])
def test_tp1_nonplain_export_needs_no_collective_and_keeps_independent_storage(monkeypatch, name, strided):
    from relax.backends.megatron.weight_update import common

    source = torch.arange(24, dtype=torch.bfloat16).reshape(6, 4).requires_grad_()
    if strided:
        source = source.T
    source.tensor_model_parallel = True
    source.partition_dim = 0
    source.partition_stride = 2 if "linear_fc1" in name else 1
    expected = source.detach().contiguous().clone()
    monkeypatch.setattr(common.mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(common.mpu, "get_tensor_model_parallel_group", lambda: "tp")
    monkeypatch.setattr(common.mpu, "get_expert_tensor_parallel_world_size", lambda: 1)
    monkeypatch.setattr(common.mpu, "get_expert_tensor_parallel_group", lambda: "etp")
    monkeypatch.setattr(common.dist, "all_gather", lambda *a, **kw: pytest.fail("TP1/ETP1 must not communicate"))
    monkeypatch.setattr(
        common.dist, "all_gather_into_tensor", lambda *a, **kw: pytest.fail("TP1 must not communicate")
    )

    single = common.all_gather_param(None, name, source)
    (batched,) = common.all_gather_params_async([(SimpleNamespace(name=name), source)])
    for output in (single, batched):
        assert output.is_contiguous() and not output.requires_grad
        assert output.data_ptr() != source.data_ptr()
        assert torch.equal(output.view(torch.uint8), expected.view(torch.uint8))
        output.add_(1)
        assert torch.equal(source, expected), "Export consumers must not mutate the source weight"
