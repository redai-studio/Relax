# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from pathlib import Path

import pytest
import torch
from fsdp_turbo.models.deepseek.deepseek_v4 import adapter, modeling
from transformers import DeepseekV4Config
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4ForCausalLM,
    DeepseekV4RotaryEmbedding,
    apply_rotary_pos_emb,
)

from relax.backends.fsdp_turbo.model_utils import load_deepseek_v4_model


def _config() -> DeepseekV4Config:
    config = DeepseekV4Config(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=3,
        layer_types=["sliding_attention", "compressed_sparse_attention", "heavily_compressed_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        q_lora_rank=16,
        o_lora_rank=8,
        o_groups=1,
        index_n_heads=2,
        index_head_dim=16,
        index_topk=2,
        sliding_window=4,
        compress_rates={"compressed_sparse_attention": 4, "heavily_compressed_attention": 8},
        partial_rotary_factor=0.5,
        hc_mult=2,
        moe_intermediate_size=16,
        n_routed_experts=2,
        num_experts_per_tok=1,
        n_shared_experts=1,
        num_hash_layers=0,
        num_nextn_predict_layers=0,
        use_cache=False,
        use_sparse_flash_attn=False,
        ops={},
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    config._attn_implementation = "eager"
    return config


@pytest.mark.parametrize("mtp_layers", [0, 1])
def test_deepseek_v4_meta_load_and_compression_match_hf(tmp_path: Path, mtp_layers: int) -> None:
    torch.manual_seed(31415)
    config = _config()
    config.num_nextn_predict_layers = mtp_layers
    config.save_pretrained(tmp_path)
    turbo = load_deepseek_v4_model(str(tmp_path), torch.bfloat16, move_to_device=False)
    assert all(p.is_meta for p in turbo.parameters())
    turbo.to_empty(device="cpu")
    adapter.materialize_deepseek_v4_model(turbo)
    turbo.float().train()
    turbo.model.config._attn_implementation = "eager"
    reference = DeepseekV4ForCausalLM(config).train()
    main_weights = {k: v for k, v in turbo.model.state_dict().items() if not k.startswith("mtp.")}
    reference.load_state_dict(main_weights, strict=True)

    tokens = torch.randint(3, config.vocab_size, (2, 20))
    tokens[1, :3] = config.pad_token_id
    mask = tokens.ne(config.pad_token_id)
    inputs = {
        "input_ids": tokens,
        "attention_mask": mask.long(),
        "labels": tokens.masked_fill(~mask, -100),
        "use_cache": False,
    }
    actual = turbo(**inputs)
    expected = reference(**inputs)
    torch.testing.assert_close(actual.logits[mask], expected.logits[mask], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(actual.loss, expected.loss)
    actual.loss.backward()
    if mtp_layers:
        assert len(actual.mtp_loss) == 1 and torch.isfinite(actual.mtp_loss[0])
        return
    expected.loss.backward()
    for layer in (1, 2):
        name = f"model.layers.{layer}.self_attn.compressor.kv_proj.weight"
        grad = turbo.model.get_parameter(name).grad
        assert grad is not None and grad.abs().max() > 0
        torch.testing.assert_close(grad, reference.get_parameter(name).grad, rtol=1e-4, atol=1e-6)


def test_deepseek_v4_sparse_indexer_selects_only_complete_groups() -> None:
    config = _config()
    config.use_sparse_flash_attn = True
    indexer = modeling.DeepseekV4Indexer(config, layer_idx=1)
    with torch.no_grad():
        indexer.position_bias.zero_()
    hidden = torch.zeros(1, 8, config.hidden_size)
    query = torch.zeros(1, 8, config.q_lora_rank)
    indices = indexer(hidden, query, torch.arange(8)[None], None, 1)

    # Four tokens complete one key. Until token eight there is at most one visible key.
    expected = torch.tensor([[-1, -1]] * 3 + [[0, -1]] * 4 + [[0, 1]])
    torch.testing.assert_close(indices[0], expected)


def test_deepseek_v4_transformers_526_compressor_construction() -> None:
    """Transformers 5.26 exposes one compressor class with a layer index."""
    config = _config()
    for layer_idx in (1, 2):
        attention = modeling.DeepseekV4Attention(config, layer_idx)
        assert attention.compressor is not None
        assert attention.compressor.layer_idx == layer_idx


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_deepseek_v4_partial_rope_matches_hf(dtype: torch.dtype) -> None:
    torch.manual_seed(95)
    x = torch.randn(2, 7, 2, 16, dtype=dtype, requires_grad=True)
    reference = x.detach().clone().requires_grad_()
    positions = torch.arange(x.size(1)).unsqueeze(0)
    cos, sin = DeepseekV4RotaryEmbedding(_config())(x, positions, layer_type="compress")
    actual = modeling._apply_partial_query_rope(x.clone(), cos, sin)
    expected = apply_rotary_pos_emb(reference.transpose(1, 2), cos, sin)
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad)
    torch.testing.assert_close(x.grad, reference.grad)
