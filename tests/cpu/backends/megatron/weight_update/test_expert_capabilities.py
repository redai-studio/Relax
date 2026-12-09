# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch


pytest.importorskip("megatron.core", reason="Bridge capability tests require Megatron Core", exc_type=ImportError)

from relax.backends.megatron.weight_update.bridge_converter import BridgeConverter  # noqa: E402
from relax.backends.megatron.weight_update.expert_routing import ExpertLayout, bf16_expert_projection  # noqa: E402


@pytest.mark.parametrize("prefix", ["model.layers.2", "model.language_model.layers.2"])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("transpose_on_export", [False, True])
def test_bridge_projection_capability_uses_existing_mapping(prefix, packed, transpose_on_export):
    source = "decoder.layers.2.mlp.experts.linear_fc1.weight3"
    target = f"{prefix}.mlp.experts"
    hf_param = (
        target + ".gate_up_proj"
        if packed
        else {"gate": target + ".3.gate_proj.weight", "up": target + ".3.up_proj.weight"}
    )
    converter = BridgeConverter.__new__(BridgeConverter)
    converter.routed_expert_projection = bf16_expert_projection
    converter._bridge_task_map = {
        source: SimpleNamespace(mapping=SimpleNamespace(hf_param=hf_param, transpose_on_export=transpose_on_export))
    }
    assert converter.supports_packed_experts([source]) is (not transpose_on_export)
    assert converter.supports_routed_expert(source)
    converter._bridge_task_map[source].mapping.hf_param = target + ".3.w1.weight"
    assert not converter.supports_packed_experts([source])
    assert not converter.supports_routed_expert(source)
    converter._bridge_task_map[source].mapping.hf_param = {"gate": target + ".3.gate_proj.weight"}
    assert not converter.supports_packed_experts([source])


@pytest.mark.parametrize("native", [False, True])
def test_v41_native_bf16_expert_mapping_routes_all_projections_to_the_same_ep_owner(monkeypatch, native) -> None:
    pytest.importorskip("megatron.bridge.models.deepseek.deepseek_v4_bridge", exc_type=ImportError)

    from megatron.bridge import AutoBridge

    from relax.backends.megatron.weight_update import bridge_converter
    from relax.models.deepseekv41.bridge import DeepSeekV41Bridge
    from relax.utils import megatron_bridge_utils

    model_bridge = DeepSeekV41Bridge()
    registry = model_bridge.mapping_registry()
    # Exercise capability selection with identical HF names on both bridges.
    selected = model_bridge if native else SimpleNamespace(mapping_registry=lambda: registry)
    auto_bridge = SimpleNamespace(_model_bridge=selected, get_conversion_tasks=lambda _: [])
    monkeypatch.setattr(AutoBridge, "from_hf_pretrained", lambda *args, **kwargs: auto_bridge)
    monkeypatch.setattr(megatron_bridge_utils, "patch_megatron_model", lambda _: nullcontext())
    monkeypatch.setattr(bridge_converter, "named_params_and_buffers", lambda *args, **kwargs: ())
    converter = BridgeConverter(SimpleNamespace(hf_checkpoint="unused"), [], None)
    converter.init_tasks()
    layout = ExpertLayout(384, 32, (0, 32, 64, 96), 128, routed_expert_projection=converter.routed_expert_projection)
    down = "decoder.layers.2.mlp.experts.linear_fc2.weight12"
    gate_up = "decoder.layers.2.mlp.experts.linear_fc1.weight12"
    shared = "decoder.layers.2.mlp.shared_experts.linear_fc1.weight"
    assert not converter.supports_routed_expert(shared)
    for source in (gate_up, down):
        assert converter.supports_routed_expert(source) is native
        hf_param = registry.megatron_to_hf_lookup(source).hf_param
        for target in hf_param.values() if isinstance(hf_param, dict) else [hf_param]:
            if native:
                assert layout.destinations(target) == (1, 33, 65, 97)
            else:
                with pytest.raises(ValueError, match="Unsupported routed-expert tensor"):
                    layout.destinations(target)


def test_v41_bf16_bridge_chunks_preserve_gate_up_and_standalone_engram():
    from megatron.bridge.models.conversion.model_bridge import WeightConversionTask

    from relax.backends.megatron.weight_update.hf_weight_iterator_bridge import _chunk_with_mla_pairing
    from relax.models.deepseekv41.bridge import DeepSeekV41Bridge

    gate = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
    up = gate + 16
    engram = gate + 32
    registry = DeepSeekV41Bridge().mapping_registry()
    converter = BridgeConverter(SimpleNamespace(vocab_size=128), [], quantization_config=None)
    converter._bridge_task_map = {}
    converter._hf_alias_checkpoint_keys = frozenset()
    payload = []
    for name, tensor in (
        ("decoder.layers.1.v41_engram.linear_wkv.weight", engram),
        ("decoder.layers.2.mlp.experts.linear_fc1.weight7", torch.cat((gate, up))),
    ):
        module = torch.nn.Module()
        module.register_parameter("weight", torch.nn.Parameter(tensor))
        module.config = SimpleNamespace()
        converter._bridge_task_map[name] = WeightConversionTask(
            param_name=name,
            global_param_name=name,
            mapping=registry.megatron_to_hf_lookup(name),
            megatron_module=module,
            param_weight=module.weight,
        )
        payload.extend(converter.convert("module.module." + name, tensor))

    chunks = list(_chunk_with_mla_pairing(payload, chunk_size=engram.nbytes + 1, extra_fused_groups=()))
    assert [name for name, _ in chunks[0]] == ["layers.1.engram.wkv.weight"]
    values = dict(item for chunk in chunks for item in chunk)
    expected = {
        "layers.1.engram.wkv.weight": engram,
        "layers.2.ffn.experts.7.w1.weight": gate,
        "layers.2.ffn.experts.7.w3.weight": up,
    }
    assert values.keys() == expected.keys()
    for name, reference in expected.items():
        torch.testing.assert_close(values[name], reference, rtol=0, atol=0)
