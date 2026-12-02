# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from relax.utils.training.ppo_utils import install_critic_value_head_in_provider


class _PassThroughDecoder(torch.nn.Module):
    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        return hidden_states


@pytest.fixture
def task_head_runtime(tmp_path):
    observer = pytest.importorskip("megatron.core.tensor_observation")
    from megatron.core import parallel_state

    dist.init_process_group(
        "gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1, timeout=timedelta(seconds=20)
    )
    try:
        parallel_state.initialize_model_parallel()
        yield observer.capture_tensor_observations
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.parametrize("family", ["gpt", "hybrid"])
def test_megatron_critic_forward_observes_replicated_values(task_head_runtime, family):
    from megatron.core.models.gpt import GPTModel
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
    from megatron.core.models.hybrid.hybrid_block import HybridStack, HybridStackSubmodules
    from megatron.core.models.hybrid.hybrid_model import HybridModel
    from megatron.core.transformer.spec_utils import ModuleSpec
    from megatron.core.transformer.transformer_config import TransformerConfig

    config = TransformerConfig(num_layers=1, hidden_size=4, num_attention_heads=1, use_cpu_initialization=True)
    layer = get_gpt_layer_local_spec()
    model_args = dict(
        config=config,
        vocab_size=8,
        max_sequence_length=8,
        position_embedding_type="none",
        share_embeddings_and_output_weights=True,
    )
    if family == "gpt":
        model = GPTModel(transformer_layer_spec=layer, **model_args)
    else:
        stack = ModuleSpec(
            module=HybridStack,
            params={"post_layer_norm": False},
            submodules=HybridStackSubmodules(attention_layer=layer),
        )
        model = HybridModel(hybrid_stack_spec=stack, hybrid_layer_pattern="*", **model_args)

    # Supply decoder activations directly so the output path runs without CUDA kernels.
    model.decoder = _PassThroughDecoder()
    install_critic_value_head_in_provider(model, "critic", post_process=True)
    with torch.no_grad():
        model.output_layer.weight.copy_(torch.tensor([[2.0, 0.0, 0.0, 0.0]]))
        model.output_layer.bias.fill_(0.5)

    hidden = torch.tensor([[[1.0, 0.0, 0.0, 0.0]], [[3.0, 0.0, 0.0, 0.0]]])
    observations = []
    with task_head_runtime(lambda *event: observations.append(event), frozenset({"output_logits"})):
        values = model(None, None, None, decoder_input=hidden)

    torch.testing.assert_close(values, torch.tensor([[[2.5], [6.5]]]))
    assert len(observations) == 1 and observations[0][4] is None
    values.sum().backward()
    torch.testing.assert_close(model.output_layer.weight.grad, torch.tensor([[4.0, 0.0, 0.0, 0.0]]))
