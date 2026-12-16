# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from pathlib import Path

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Megatron initializes expert bias on CUDA")
@pytest.mark.parametrize("deferred", [False, True], ids=["constructor", "deferred"])
def test_vision_router_loads_bias_after_layer_assignment(tmp_path: Path, deferred: bool) -> None:
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.transformer_config import TransformerConfig
    from safetensors.torch import save_file

    from relax.models.deepseekv41.router import V41VisionRouter

    name = "layers.2.ffn.gate.bias_vl"
    shard = tmp_path / "model.safetensors"
    save_file({name: torch.tensor([0.0, 1.0], dtype=torch.float32)}, shard)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {name: shard.name}}))
    config = TransformerConfig(
        num_layers=3,
        hidden_size=16,
        num_attention_heads=1,
        num_moe_experts=2,
        moe_router_topk=1,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_load_balancing_type="none",
    )
    config.v41_hf_checkpoint = str(tmp_path)
    config.v41_image_token_id = 99
    layer_kwargs = {} if deferred else {"layer_number": 3}
    router = V41VisionRouter(config=config, pg_collection=ProcessGroupCollection(), **layer_kwargs)
    logits = torch.zeros(2, 1, 2, device="cuda")
    input_ids = torch.tensor([[7, 99]], device="cuda")
    if deferred:
        with pytest.raises(RuntimeError, match="set_layer_number"):
            router.routing(logits, input_ids=input_ids)
        router.set_layer_number(3)

    # With equal logits, text and image selection biases favor opposite experts.
    router.expert_bias[0] = 1.0
    _, routes = router.routing(logits, input_ids=input_ids)
    torch.testing.assert_close(routes, torch.tensor([[True, False], [False, True]], device="cuda"))

    # Reassigning the same layer must reuse its bias without reopening the checkpoint.
    shard.unlink()
    router.set_layer_number(3)
    _, repeated_routes = router.routing(logits, input_ids=input_ids)
    torch.testing.assert_close(repeated_routes, routes)
