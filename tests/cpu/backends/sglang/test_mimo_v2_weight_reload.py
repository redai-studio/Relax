# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import torch

from tests.backends.sglang.weight_loading_utils import empty_module


@torch.no_grad()
def test_mimo_v2_reload_scales_only_projections_in_the_current_bucket() -> None:
    from sglang.srt.models.mimo_v2 import MiMoV2ForCausalLM

    model = empty_module(MiMoV2ForCausalLM)
    model.config = SimpleNamespace(
        n_routed_experts=1, encoder_only=False, tie_word_embeddings=False, attention_value_scale=0.5
    )
    model._is_multimodal = False
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
    for layer in model.model.layers:
        layer.self_attn = torch.nn.Module()
        layer.self_attn.o_proj = torch.nn.Linear(1, 1, bias=False, dtype=torch.bfloat16)

    def projection(index: int, value: float) -> tuple[str, torch.Tensor]:
        return f"model.layers.{index}.self_attn.o_proj.weight", torch.tensor([[value]], dtype=torch.bfloat16)

    model.load_weights([projection(0, 2.0), projection(1, 4.0)])
    # Updating the later layer must neither rescale nor invalidate the earlier one.
    model.load_weights([projection(1, 8.0)])
    first, second = (layer.self_attn.o_proj for layer in model.model.layers)
    torch.testing.assert_close(first.weight, torch.full_like(first.weight, 1.0))
    torch.testing.assert_close(second.weight, torch.full_like(second.weight, 4.0))

    # A new version still needs one fold for each freshly loaded projection.
    model.load_weights([projection(0, 6.0)])
    torch.testing.assert_close(first.weight, torch.full_like(first.weight, 3.0))
    torch.testing.assert_close(second.weight, torch.full_like(second.weight, 4.0))
