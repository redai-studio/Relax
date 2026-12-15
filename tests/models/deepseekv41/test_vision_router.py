# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from pathlib import Path

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Megatron initializes expert bias on CUDA")
def test_vision_router_loads_bias_after_layer_assignment(tmp_path: Path) -> None:
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.transformer_config import TransformerConfig
    from safetensors.torch import save_file

    from relax.models.deepseekv41.router import V41VisionRouter

    name = "layers.2.ffn.gate.bias_vl"
    save_file({name: torch.tensor([0.0, 1.0])}, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {name: "model.safetensors"}}))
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
    router = V41VisionRouter(config=config, pg_collection=ProcessGroupCollection())
    router.set_layer_number(3)

    # With equal logits, text and image selection biases favor opposite experts.
    router.expert_bias[0] = 1.0
    logits = torch.zeros(2, 1, 2, device="cuda")
    _, routes = router.routing(logits, input_ids=torch.tensor([[7, 99]], device="cuda"))
    torch.testing.assert_close(routes, torch.tensor([[True, False], [False, True]], device="cuda"))
