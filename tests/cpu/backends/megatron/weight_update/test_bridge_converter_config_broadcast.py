# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""PP weight conversion must not serialize live training state."""

import json
import pickle
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch


pytest.importorskip("megatron.core")
from megatron.core.process_groups_config import ProcessGroupCollection  # noqa: E402

from relax.backends.megatron.weight_update import bridge_converter  # noqa: E402


@pytest.mark.parametrize(
    "sync_config,preserves_tensors,filtered",
    [(None, False, False), ({"type": "delta_sharded"}, False, True)],
    ids=["native_full_default", "delta"],
)
def test_model_export_hook_preserves_checkpoint_schema(sync_config, preserves_tensors, filtered):
    task = object()
    state = {"model.weight": None}

    class ModelExport:
        def maybe_modify_converted_hf_weight(self, actual_task, weights, actual_state):
            assert actual_task is task
            assert actual_state is state
            return {name: value for name, value in weights.items() if name in actual_state}

    model_bridge = ModelExport()
    model_bridge.hf_export_preserves_tensors = preserves_tensors
    args = SimpleNamespace(memory_weight_sync_config=sync_config, fully_async=True, hybrid=False, bf16=True)
    converter = bridge_converter.BridgeConverter(args, [], None)
    converter._bridge_task_map = {"decoder.weight": task}
    converter._bind_model_export_hook(
        SimpleNamespace(_model_bridge=model_bridge, hf_pretrained=SimpleNamespace(state=state))
    )
    assert converter.local_hf_postprocess_preserves_bits("decoder.weight", frozenset(state)) is not filtered
    weight = torch.tensor([1.0, -0.0], dtype=torch.bfloat16)
    result = converter.postprocess_hf_outputs(
        "decoder.weight", {"model.weight": weight, "model.synthetic.weight": torch.ones_like(weight)}
    )
    assert [name for name, _ in result] == (
        ["model.weight"] if filtered else ["model.weight", "model.synthetic.weight"]
    )
    assert result[0][1] is weight
    assert result[0][1].dtype == torch.bfloat16
    assert result[0][1].shape == (2,)
    assert torch.equal(result[0][1].view(torch.int16), torch.tensor([0x3F80, -32768], dtype=torch.int16))


@pytest.mark.parametrize(
    "scale_name,weight_dtype,expected",
    [
        (None, None, True),
        ("model.scale", None, False),
        ("model.scale", torch.bfloat16, True),
        ("other.scale", None, True),
    ],
)
def test_native_dsv4_postprocess_identity_is_qualified_by_checkpoint_scale_keys(scale_name, weight_dtype, expected):
    from megatron.bridge.models.deepseek.deepseek_v4_bridge import DeepSeekV4Bridge

    if not hasattr(DeepSeekV4Bridge, "hf_export_preserves_tensor_bits"):
        pytest.skip("requires the native Megatron export-identity patch")
    task = SimpleNamespace(weight_dtype=weight_dtype)
    state = {"model.weight": None}
    if scale_name is not None:
        state[scale_name] = None
    converter = bridge_converter.BridgeConverter(
        SimpleNamespace(
            memory_weight_sync_config={"type": "delta_sharded"}, fully_async=True, hybrid=False, bf16=True
        ),
        [],
        None,
    )
    converter._bridge_task_map = {"decoder.weight": task}
    converter._bind_model_export_hook(
        SimpleNamespace(_model_bridge=DeepSeekV4Bridge(), hf_pretrained=SimpleNamespace(state=state))
    )
    assert converter.local_hf_postprocess_preserves_bits("decoder.weight", frozenset({"model.weight"})) is expected
    if expected:
        weight = torch.tensor([1.0, -0.0], dtype=torch.bfloat16)
        assert converter.postprocess_hf_outputs("decoder.weight", {"model.weight": weight})[0][1] is weight

    # The native hook rewrites scorer keys before selecting the scale pair.
    scorer = "layers.0.indexer.scorer.weights_proj.weight"
    legacy = "layers.0.indexer.weights_proj.weight"
    converter._model_export_state = {legacy: None, "layers.0.indexer.weights_proj.scale": None}
    assert converter.local_hf_postprocess_preserves_bits("decoder.weight", frozenset({scorer})) is (
        weight_dtype is not None
    )

    class NumericExport(DeepSeekV4Bridge):
        def maybe_modify_converted_hf_weight(self, actual_task, weights, actual_state):
            return {name: value + 1 for name, value in weights.items()}

    converter._model_export_hook = NumericExport().maybe_modify_converted_hf_weight
    assert not converter.local_hf_postprocess_preserves_bits("decoder.weight", frozenset({"model.weight"}))


def test_native_full_gemma4_bridge_filters_synthetic_v_and_preserves_bits(tmp_path):
    from megatron.bridge.models.hf_pretrained.state import SafeTensorsStateSource, StateDict
    from safetensors.torch import save_file

    from relax.models.gemma4.gemma4_bridge import Gemma4DenseBridge

    names = [f"model.language_model.layers.5.self_attn.{projection}_proj.weight" for projection in "qkv"]
    weights = [torch.tensor([1.0, -0.0], dtype=torch.bfloat16) for _ in names]
    save_file(dict(zip(names[:2], weights[:2], strict=True)), tmp_path / "weights.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(names[:2], "weights.safetensors")})
    )
    state = StateDict(SafeTensorsStateSource(tmp_path))
    model_bridge = Gemma4DenseBridge()
    args = SimpleNamespace(memory_weight_sync_config=None, fully_async=True, hybrid=False, bf16=True)
    converter = bridge_converter.BridgeConverter(args, [], None)
    converter._bridge_task_map = {"decoder.weight": object()}
    converter._bind_model_export_hook(
        SimpleNamespace(_model_bridge=model_bridge, hf_pretrained=SimpleNamespace(state=state))
    )
    result = converter.postprocess_hf_outputs("decoder.weight", dict(zip(names, weights, strict=True)))
    assert [name for name, _ in result] == names[:2]
    expected = torch.tensor([0x3F80, -32768], dtype=torch.int16)
    for (_, output), original in zip(result, weights[:2], strict=True):
        assert output is original
        assert output.dtype == torch.bfloat16
        assert output.shape == (2,)
        assert torch.equal(output.view(torch.int16), expected)


class _RuntimeState:
    def __reduce__(self):
        raise TypeError("cannot pickle rank-local state")

    def scale_loss(self, value):
        return value


@dataclass
class _Task:
    megatron_module: object = None


@dataclass
class _ProviderConfig:
    hidden_size: int
    num_attention_heads: int


@pytest.mark.parametrize("config_type", [SimpleNamespace, _ProviderConfig])
def test_config_broadcast_removes_runtime_state_and_preserves_local_config(monkeypatch, config_type):
    state = _RuntimeState()
    groups = ProcessGroupCollection(tp=state)
    config = config_type(hidden_size=7168, num_attention_heads=96)
    hook = lambda chunks: chunks
    config._pg_collection = groups
    config.grad_scale_func = state.scale_loss
    config._pre_wrap_hooks = [hook]
    config.opaque_state = state
    remote_config = SimpleNamespace(hidden_size=1152, num_attention_heads=16)
    converter = bridge_converter.BridgeConverter.__new__(bridge_converter.BridgeConverter)
    converter._configs_broadcast_done = False
    converter._config_map = {"language_model": config}
    converter._bridge_task_map = {"vision_model.weight": _Task()}
    group = object()
    calls = []
    monkeypatch.setattr(bridge_converter.mpu, "get_pipeline_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(bridge_converter.mpu, "get_pipeline_model_parallel_group", lambda: group)

    def gather(*, obj, object_list, group):
        calls.append(group)
        wire = pickle.loads(pickle.dumps(obj))
        assert wire["language_model"].hidden_size == 7168
        assert wire["language_model"].num_attention_heads == 96
        object_list[:] = [wire, {"vision_model": remote_config}]

    monkeypatch.setattr(bridge_converter.dist, "all_gather_object", gather)
    converter.broadcast_and_apply_configs()
    converter.broadcast_and_apply_configs()
    assert calls == [group]
    assert converter._config_map["language_model"] is config
    assert config._pg_collection is groups
    assert config.grad_scale_func.__self__ is state
    assert config._pre_wrap_hooks == [hook]
    assert config.opaque_state is state
    assert converter._bridge_task_map["vision_model.weight"].megatron_module.config is remote_config


def test_config_broadcast_failure_does_not_mark_complete(monkeypatch):
    converter = bridge_converter.BridgeConverter.__new__(bridge_converter.BridgeConverter)
    converter._configs_broadcast_done = False
    converter._config_map = {}
    converter._bridge_task_map = {}
    monkeypatch.setattr(bridge_converter.mpu, "get_pipeline_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(bridge_converter.mpu, "get_pipeline_model_parallel_group", lambda: object())

    def fail(**kwargs):
        raise RuntimeError("collective failed")

    monkeypatch.setattr(bridge_converter.dist, "all_gather_object", fail)
    with pytest.raises(RuntimeError, match="collective failed"):
        converter.broadcast_and_apply_configs()
    assert not converter._configs_broadcast_done


def test_remote_gemma4_qkv_conversion_uses_owner_layer_geometry(monkeypatch):
    from megatron.bridge import AutoBridge
    from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
    from megatron.bridge.models.conversion.model_bridge import WeightConversionTask
    from megatron.bridge.models.gemma.gemma4_bridge import _Gemma4QKVMapping

    local_name = "decoder.layers.0.self_attention.linear_qkv.weight"
    remote_name = "decoder.layers.5.self_attention.linear_qkv.weight"
    sliding = SimpleNamespace(hidden_size=2, num_attention_heads=2, num_query_groups=1, kv_channels=1)
    full = SimpleNamespace(hidden_size=2, num_attention_heads=2, num_query_groups=1, kv_channels=2)
    # Two Q heads, one K head and one V head. Full attention doubles head width.
    local_weight = torch.arange(8, dtype=torch.bfloat16).reshape(4, 2)
    remote_weight = torch.arange(16, dtype=torch.bfloat16).reshape(8, 2)

    def task(name, config, weight):
        return WeightConversionTask(
            param_name=name,
            global_param_name=name,
            mapping=_Gemma4QKVMapping(megatron_param=name, q="q", k="k", v="v"),
            megatron_module=SimpleNamespace(config=config, tensor_model_parallel=True, partition_dim=0),
            param_weight=weight,
        )

    local_task = task(local_name, sliding, local_weight)
    remote_task = task(remote_name, full, remote_weight)
    registry = MegatronMappingRegistry(local_task.mapping, remote_task.mapping)
    tasks = [remote_task]
    bridge = SimpleNamespace(
        hf_pretrained=SimpleNamespace(state={}),
        _model_bridge=SimpleNamespace(mapping_registry=lambda: registry),
        get_conversion_tasks=lambda _: tasks,
    )
    monkeypatch.setattr(AutoBridge, "from_hf_pretrained", lambda *args, **kwargs: bridge)
    monkeypatch.setattr(bridge_converter, "named_params_and_buffers", lambda *args, **kwargs: [])
    args = SimpleNamespace(hf_checkpoint="unused", vocab_size=2)
    model = torch.nn.Module()
    model.config = SimpleNamespace(share_embeddings_and_output_weights=False)
    owner = bridge_converter.BridgeConverter(args, [model], None)
    owner.init_tasks()
    tasks = [local_task]
    receiver = bridge_converter.BridgeConverter(args, [model], None)
    receiver.init_tasks()
    monkeypatch.setattr(bridge_converter.mpu, "get_pipeline_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(bridge_converter.mpu, "get_pipeline_model_parallel_group", lambda: object())

    def gather(*, obj, object_list, group):
        object_list[:] = [obj, pickle.loads(pickle.dumps(owner._config_map))]

    monkeypatch.setattr(bridge_converter.dist, "all_gather_object", gather)
    receiver.broadcast_and_apply_configs()
    converted = dict(receiver.convert(remote_name, remote_weight))
    for name, expected in (("q", remote_weight[:4]), ("k", remote_weight[4:6]), ("v", remote_weight[6:])):
        assert torch.equal(converted[name].view(torch.int16), expected.view(torch.int16))
    assert receiver._bridge_task_map[local_name].megatron_module.config is sliding
