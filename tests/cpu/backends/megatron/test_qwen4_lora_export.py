# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize("per_expert", [False, True], ids=["shared", "per-expert"])
def test_qwen4_packed_fc1_export_restores_gate_up_rows(monkeypatch, per_expert):
    pytest.importorskip("megatron.bridge", exc_type=ImportError)
    from megatron.bridge.models.conversion.model_bridge import WeightConversionTask
    from megatron.bridge.models.conversion.param_mapping import ColumnParallelMapping
    from megatron.bridge.models.conversion.peft_bridge import AdapterWeightConversionTask
    from megatron.core import parallel_state
    from transformers import AutoConfig

    from relax.models.qwen4.bridge import Qwen4MoeVLBridge

    bridge = Qwen4MoeVLBridge()
    bridge.hf_pretrained = AutoConfig.for_model("qwen4_moe")
    prefix = "language_model.decoder.layers.0.mlp.experts.linear_fc1"
    target = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    monkeypatch.setattr(ColumnParallelMapping, "tp_size", property(lambda self: 2))
    monkeypatch.setattr(ColumnParallelMapping, "pp_size", property(lambda self: 1))
    monkeypatch.setattr(parallel_state, "get_expert_model_parallel_world_size", lambda: 1)

    def factor_task(side, rank0, rank1):
        name = f"{prefix}.adapter.{side}.weight"
        hf_name = bridge._resolve_hf_adapter_param_name(
            bridge.mapping_registry(), prefix, f".{side}.weight", ".weight0", None
        )
        mapping = ColumnParallelMapping(name, hf_name)
        shards = [torch.tensor(rows) for rows in (rank0, rank1)]
        if per_expert:
            shards = [shard.unsqueeze(0) for shard in shards]
        monkeypatch.setattr(mapping, "gather_from_tp_ranks", lambda local: [local, shards[1]])
        return WeightConversionTask(name, name, mapping, param_weight=shards[0])

    a = factor_task("linear_in", [[1.0]], [[0.0]])
    b = factor_task("linear_out", [[10.0, 0.0], [20.0, 0.0]], [[11.0, 0.0], [21.0, 0.0]])
    task = AdapterWeightConversionTask(prefix, None, 2, 2, a, b, requires_expert_splits=per_expert)
    adapters = bridge.materialize_adapter_weights([task])
    base_task = SimpleNamespace(global_param_name=f"{prefix}.weight0", mapping=SimpleNamespace(ep_size=1))
    merged = bridge._merge_grouped_export_adapter_weights(base_task, {target: torch.zeros(4, 1)}, adapters, 1)
    # Each rank supplied [gate_i, up_i]. HF stores both gate rows first.
    expected = torch.tensor([10.0, 11.0, 20.0, 21.0])
    torch.testing.assert_close(merged[target][:, 0], expected)

    monkeypatch.setattr(bridge, "build_adapter_conversion_tasks", lambda *args, **kwargs: {prefix: [task]})
    model = SimpleNamespace(config=SimpleNamespace(num_moe_experts=1))
    sidecar = dict(bridge.stream_adapter_weights_megatron_to_hf([model], show_progress=False))
    torch.testing.assert_close(sidecar[f"{target}.lora_B.weight"][0, :, 0], expected)
