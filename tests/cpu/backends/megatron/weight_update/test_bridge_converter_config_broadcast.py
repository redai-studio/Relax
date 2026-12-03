# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""PP weight conversion must not serialize live training state."""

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
    [(None, False, False), (None, True, True), ({"type": "delta_sharded"}, False, True)],
    ids=["native_full_default", "native_full_directory_filter", "delta"],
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
    weight = torch.tensor([1.0, -0.0], dtype=torch.bfloat16)
    result = converter.postprocess_hf_outputs(
        "decoder.weight", {"model.weight": weight, "model.synthetic.weight": torch.ones_like(weight)}
    )
    assert [name for name, _ in result] == (
        ["model.weight"] if filtered else ["model.weight", "model.synthetic.weight"]
    )
    assert result[0][1] is weight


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
