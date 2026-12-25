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
    args = SimpleNamespace(fully_async=True, hybrid=False, bf16=True)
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
    local_converted = dict(receiver.convert(local_name, local_weight))
    for name, expected in (("q", local_weight[:2]), ("k", local_weight[2:3]), ("v", local_weight[3:])):
        assert torch.equal(local_converted[name].view(torch.int16), expected.view(torch.int16))


def test_dsv4_quantized_source_bf16_target_consistent_across_delta_off_fallback_and_seed():
    from megatron.bridge.models.conversion.model_bridge import WeightConversionTask
    from megatron.bridge.models.deepseek.deepseek_v4_bridge import DeepSeekV4Bridge

    from relax.backends.megatron.weight_update.delta_weight_sync.factory import create_delta_exporter

    class _PatchedDSv4Bridge(DeepSeekV4Bridge):
        if not hasattr(DeepSeekV4Bridge, "hf_export_preserves_tensor_bits"):

            def hf_export_preserves_tensor_bits(self, task, hf_names, hf_state_dict):
                if task.weight_dtype is not None:
                    return True
                return not any(
                    n.endswith(".weight") and n[: -len(".weight")] + ".scale" in hf_state_dict for n in hf_names
                )

    w_key = "layers.0.attn.wq_a.weight"
    s_key = "layers.0.attn.wq_a.scale"
    bias_key = "layers.0.ffn.gate.bias"
    # Quantized training source checkpoint contains weight + .scale and omits synthetic ffn.gate.bias.
    bf16_weight = torch.linspace(-1.0, 1.0, 128, dtype=torch.bfloat16).reshape(8, 16)
    hf_state = {w_key: torch.zeros((8, 16), dtype=torch.uint8), s_key: torch.ones((8, 1), dtype=torch.float32)}
    raw_task = WeightConversionTask(
        param_name="decoder.layers.0.self_attention.linear_q_down_proj.weight",
        global_param_name="decoder.layers.0.self_attention.linear_q_down_proj.weight",
        mapping=object(),
        megatron_module=None,
        param_weight=bf16_weight,
    )
    bias_task = WeightConversionTask(
        param_name="decoder.layers.0.mlp.router.expert_bias",
        global_param_name="decoder.layers.0.mlp.router.expert_bias",
        mapping=object(),
        megatron_module=None,
        param_weight=torch.zeros(4, dtype=torch.bfloat16),
    )

    model_bridge = _PatchedDSv4Bridge()
    # Sanity check: without weight_dtype set on the task, DSv4's real hook requantizes using .scale.
    requantized = model_bridge.maybe_modify_converted_hf_weight(raw_task, {w_key: bf16_weight}, hf_state)
    assert s_key in requantized and requantized[w_key].dtype != torch.bfloat16

    def _run_path(mem_cfg):
        args = SimpleNamespace(
            fully_async=True,
            hybrid=False,
            bf16=True,
            use_megatron_fsdp=False,
            megatron_to_hf_mode="bridge",
            lora_rank=0,
            mtp_num_layers=0,
            rollout_external=False,
            sglang_pp_size=1,
            sglang_dp_size=1,
            sglang_attn_dp_size=1,
            sglang_dtype="auto",
            sglang_quantization=None,
            sglang_speculative_algorithm=None,
            sglang_config=None,
            memory_weight_sync_config=mem_cfg,
        )
        converter = bridge_converter.BridgeConverter(args, [], quantization_config=None)
        converter._bridge_task_map = {
            raw_task.global_param_name: raw_task,
            bias_task.global_param_name: bias_task,
        }
        converter._hf_alias_checkpoint_keys = frozenset()
        converter._bind_model_export_hook(
            SimpleNamespace(_model_bridge=model_bridge, hf_pretrained=SimpleNamespace(state=hf_state))
        )
        out_w = dict(converter.postprocess_hf_outputs(raw_task.global_param_name, {w_key: bf16_weight}))
        out_b = dict(converter.postprocess_hf_outputs(bias_task.global_param_name, {bias_key: bias_task.param_weight}))
        assert converter.local_hf_postprocess_preserves_bits(raw_task.global_param_name, frozenset({w_key})) is True
        return args, out_w, out_b

    _, off_w, off_b = _run_path(None)
    fb_args, fb_w, fb_b = _run_path({"host_budget_bytes": 16 << 20})
    assert create_delta_exporter(fb_args, [], model_name="dsv4", quantization_config=None, param_filter=None) is None
    _, seed_w, seed_b = _run_path({"transport": "nccl_socket"})

    for out_w, out_b in ((off_w, off_b), (fb_w, fb_b), (seed_w, seed_b)):
        assert list(out_w.keys()) == [w_key]
        assert out_w[w_key].dtype == torch.bfloat16
        assert torch.equal(out_w[w_key].view(torch.int16), bf16_weight.view(torch.int16))
        assert out_b == {}
