# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from types import SimpleNamespace

import pytest
from transformers import PretrainedConfig


def _dsv4_configs(tmp_path, logical_layers, logical_layout, mtp_layers, pp_size):
    dsv4 = pytest.importorskip("megatron.bridge.models.deepseek.deepseek_v4_bridge")

    class Config(PretrainedConfig):
        model_type = "deepseek_v4"

    ratios = ([0, 4, 128] * logical_layers)[:logical_layers]
    hf_config = Config(
        num_hidden_layers=logical_layers,
        hidden_size=4096,
        intermediate_size=2048,
        num_attention_heads=64,
        vocab_size=129280,
        head_dim=512,
        qk_rope_head_dim=64,
        q_lora_rank=1024,
        o_groups=8,
        o_lora_rank=1024,
        compress_ratios=ratios,
        num_nextn_predict_layers=mtp_layers or 0,
        sliding_window=128,
        index_n_heads=64,
        index_head_dim=128,
        index_topk=512,
        hc_mult=4,
        hc_sinkhorn_iters=20,
        scoring_func="sqrtsoftplus",
        num_experts_per_tok=6,
        routed_scaling_factor=1.5,
        norm_topk_prob=True,
        num_hash_layers=3,
        n_routed_experts=256,
        swiglu_limit=10.0,
        moe_intermediate_size=2048,
        n_shared_experts=1,
        tie_word_embeddings=False,
    )
    # Match the checkpoint-specific config, which exposes the raw RoPE fields.
    hf_config.rope_theta = 10000
    hf_config.rope_scaling = {"factor": 16, "original_max_position_embeddings": 65536}
    provider = dsv4.DeepSeekV4Bridge().provider_bridge(SimpleNamespace(config=hf_config))
    args = SimpleNamespace(
        num_layers=logical_layers,
        hybrid_layer_pattern=None,
        pipeline_model_parallel_size=pp_size,
        pipeline_model_parallel_layout=logical_layout,
        decoder_first_pipeline_num_layers=6 if logical_layout is None else None,
        moe_layer_freq=[1] * logical_layers,
        mtp_num_layers=mtp_layers,
        fp16=False,
        bf16=True,
        bias_swiglu_fusion=False,
        apply_dsa_kernel_fusion=False,
        gradient_accumulation_fusion=False,
        moe_token_dispatcher_type="alltoall",
        moe_router_load_balancing_type="none",
        moe_shared_expert_overlap=False,
        apply_rope_fusion=False,
        vision_dp_when_tp=False,
        allgather_cp=False,
        save=str(tmp_path),
    )

    return dsv4, args, provider


@pytest.mark.parametrize(
    ("logical_layers", "logical_layout", "mtp_layers", "expected_stage_counts"),
    [
        (43, "Ettt|tttt|ttttt|tttttt|tttttt|ttttttt|ttttttt|tttttL", None, [3, 4, 5, 6, 6, 7, 7, 5]),
        (43, None, 1, [6, 6, 6, 5, 5, 5, 5, 5]),
        (61, "Et*29|t*32mL", 1, [29, 32]),
    ],
)
def test_dsv4_bridge_preserves_logical_recipe_stages(
    tmp_path, logical_layers, logical_layout, mtp_layers, expected_stage_counts
):
    dsv4, args, provider = _dsv4_configs(
        tmp_path, logical_layers, logical_layout, mtp_layers, len(expected_stage_counts)
    )
    from megatron.core.transformer.enums import LayerType

    from relax.backends.megatron.model_provider import _configure_bridge_provider

    _configure_bridge_provider(args, provider)

    assert args.num_layers == logical_layers  # SGLang still has one route column per HF block.
    assert args.hybrid_layer_pattern is None
    assert args.pipeline_model_parallel_layout == logical_layout
    # CUDA's newer Bridge owns two native modules per block. ROCm's older
    # Bridge owns one transformer module with both attention and MoE.
    split_decoder = hasattr(dsv4, "DeepSeekV4HybridModelProvider")
    sublayers_per_block = 2 if split_decoder else 1
    assert provider.num_layers == logical_layers * sublayers_per_block
    expected_decoder_counts = [count * sublayers_per_block for count in expected_stage_counts]
    pp_stages = [rank[0] for rank in provider.pipeline_model_parallel_layout.layout]
    assert [stage.count(LayerType.decoder) for stage in pp_stages] == expected_decoder_counts
    assert pp_stages[0][0] == LayerType.embedding
    assert pp_stages[-1][-1] == LayerType.loss
    assert pp_stages[-1].count(LayerType.mtp) == (mtp_layers or 0)
    if split_decoder:
        main_pattern, _, mtp_pattern = provider.hybrid_layer_pattern.partition("/")
        assert [len(stage) for stage in main_pattern.split("|")] == expected_decoder_counts
        assert main_pattern.replace("|", "") == ("WECEHE" * logical_layers)[: 2 * logical_layers]
        assert mtp_pattern == ("WE" if mtp_layers else "")


def test_dsv4_bridge_rejects_rollout_layer_count_mismatch(tmp_path):
    dsv4, args, provider = _dsv4_configs(tmp_path, 43, None, 1, 8)
    if not hasattr(dsv4, "DeepSeekV4HybridModelProvider"):
        pytest.skip("The legacy DeepSeek-V4 Bridge has no split decoder layout")

    from relax.backends.megatron.model_provider import _configure_bridge_provider

    # The argument parser can bypass HF validation, but replay still uses this width.
    args.num_layers = 42
    with pytest.raises(ValueError, match=r"--num-layers=42.*43 logical decoder layers"):
        _configure_bridge_provider(args, provider)
