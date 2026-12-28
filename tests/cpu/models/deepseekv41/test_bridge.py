# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU conversion tests, run with the Bridge/Transformers training-image
dependencies."""

from __future__ import annotations

import pickle
from argparse import Namespace
from copy import deepcopy
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest


torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("megatron.bridge.models.conversion.model_bridge")

from megatron.bridge.models.conversion.auto_bridge import AutoBridge  # noqa: E402

from relax.models.deepseekv41.bridge import DeepSeekV41Bridge  # noqa: E402
from relax.models.deepseekv41.configuration import (  # noqa: E402
    DeepSeekV41Config,
    register_hf_config,
)
from relax.models.deepseekv41.execution_config import validate_execution_config  # noqa: E402
from relax.models.deepseekv41.provider import DeepSeekV41ModelProvider  # noqa: E402
from relax.utils.misc import resolve_is_vl_model  # noqa: E402


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def checkpoint_config() -> dict[str, Any]:
    """Original nested schema, reduced dimensions, and no external model-
    directory dependency."""
    return {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "dtype": "bfloat16",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "image_token_id": 127,
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": 128,
            "hidden_size": 128,
            "moe_intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "qk_rope_head_dim": 16,
            "q_lora_rank": 64,
            "o_lora_rank": 16,
            "o_groups": 2,
            "hidden_act": "silu",
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-20,
            "attention_bias": False,
            "attention_dropout": 0.0,
            "initializer_range": 0.02,
            "tie_word_embeddings": False,
            "max_position_embeddings": 128,
            "rope_theta": 10000,
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 2,
                "beta_fast": 32,
                "beta_slow": 1,
                "original_max_position_embeddings": 64,
            },
            "n_routed_experts": 4,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "scoring_func": "sqrtsoftplus",
            "topk_method": "noaux_tc",
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.5,
            "sliding_window": 16,
            "compress_ratios": [0, 2, 1, 1, 0],
            "compress_rope_theta": 160000,
            "kv_source_layer_ids": [1, 2],
            "index_source_layer_ids": [1, 2],
            "index_n_heads": 4,
            "index_head_dim": 32,
            "index_topk": 4,
            "candidate_source_layer_id": 2,
            "candidate_topk_blocks": 8,
            "candidate_block_size": 2,
            "hc_mult": 4,
            "hc_sinkhorn_iters": 20,
            "hc_eps": 1e-6,
            "engram_layer_ids": [1],
            "engram_num_embeddings": [64],
            "engram_max_ngram_size": 4,
            "engram_vocab_size": 32,
            "engram_n_heads": 2,
            "engram_head_dim": 16,
            "engram_pad_token_id": 2,
            "engram_compressed_vocab_size": 32,
            "num_nextn_predict_layers": 1,
            "dspark_block_size": 5,
            "dspark_target_layer_ids": [3],
        },
        "vision_config": {"model_type": "deepseek_v41_vision", "hidden_size": 32},
    }


@pytest.fixture
def bridge(checkpoint_config: dict[str, Any]) -> DeepSeekV41Bridge:
    result = DeepSeekV41Bridge()
    result.hf_config = DeepSeekV41Config(**deepcopy(checkpoint_config))
    return result


def test_training_registration_restores_rollout_override_without_rebinding_config(
    monkeypatch: pytest.MonkeyPatch, checkpoint_config: dict[str, Any], tmp_path: Path
) -> None:
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    from relax.models import load_training_hf_config
    from relax.models.deepseekv41 import configuration

    class RolloutOnlyConfig(transformers.PretrainedConfig):
        model_type = "deepseek_v41"

    original = configuration.DeepSeekV41Config
    original(**deepcopy(checkpoint_config)).save_pretrained(tmp_path)
    monkeypatch.setitem(CONFIG_MAPPING._extra_content, "deepseek_v41", RolloutOnlyConfig)
    register_hf_config()
    assert CONFIG_MAPPING["deepseek_v41"] is RolloutOnlyConfig
    assert configuration.DeepSeekV41Config is original
    config = load_training_hf_config(str(tmp_path))
    assert CONFIG_MAPPING["deepseek_v41"] is original
    assert type(pickle.loads(pickle.dumps(config))) is original
    assert config.text_config.num_hidden_layers == checkpoint_config["text_config"]["num_hidden_layers"]
    assert config.vision_config == checkpoint_config["vision_config"]


@pytest.mark.parametrize("with_vision", [False, True])
def test_autobridge_selects_v41_provider_without_hf_model_instantiation(
    checkpoint_config: dict[str, Any], tmp_path: Path, with_vision: bool
) -> None:
    if not with_vision:
        del checkpoint_config["vision_config"]
    (tmp_path / "processor_config.json").write_text("{}")
    config = DeepSeekV41Config(**deepcopy(checkpoint_config))
    original = deepcopy(config.to_dict())
    auto_bridge = AutoBridge.from_hf_config(config)

    provider = auto_bridge.to_megatron_provider(load_weights=False)

    assert isinstance(provider, DeepSeekV41ModelProvider)
    assert provider.num_layers == 4
    assert provider.v41_kv_source_layer_ids == (1, 2)
    assert provider.v41_hf_config == config.to_dict() == original
    assert resolve_is_vl_model(provider, str(tmp_path)) is with_vision
    assert (provider.relax_multimodal_input_packer_path is not None) is with_vision
    assert provider.relax_first_stage_only_mm_fields == (("pixel_values",) if with_vision else ())


@pytest.mark.parametrize(
    ("site", "hf_scale"),
    [("self_attention_hyper_connection", "hc_attn_scale"), ("mlp_hyper_connection", "hc_ffn_scale")],
)
def test_hc_alpha_import_export_preserves_fp32_and_secondary_is_noop(
    bridge: DeepSeekV41Bridge, site: str, hf_scale: str
) -> None:
    registry = bridge.mapping_registry()
    scale = torch.tensor([1.0001, 1.0002, 1.0003], dtype=torch.float32)
    module = SimpleNamespace(
        alpha_pre=torch.nn.Parameter(torch.zeros(1)),
        alpha_post=torch.nn.Parameter(torch.zeros(1)),
        alpha_res=torch.nn.Parameter(torch.zeros(1)),
    )
    for index, suffix in enumerate(("pre", "post", "res")):
        mapping = registry.megatron_to_hf_lookup(f"decoder.layers.1.{site}.alpha_{suffix}")
        assert mapping is not None
        assert mapping.hf_param == f"layers.1.{hf_scale}"
        loaded = mapping.hf_to_megatron(scale, module)
        assert torch.equal(loaded, scale[index : index + 1])
        getattr(module, f"alpha_{suffix}").data.copy_(loaded)
        if index:
            assert mapping.megatron_to_hf(loaded, module) == {}
    primary = registry.megatron_to_hf_lookup(f"decoder.layers.1.{site}.alpha_pre")
    exported = primary.megatron_to_hf(module.alpha_pre.detach(), module)
    assert exported[f"layers.1.{hf_scale}"].dtype == torch.float32
    assert torch.equal(exported[f"layers.1.{hf_scale}"], scale)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_bf16_and_fp32_import_are_not_requantized_or_downcast(bridge: DeepSeekV41Bridge, dtype: Any) -> None:
    weight = torch.tensor([[1.0001, -1.0002]], dtype=dtype)
    name = "layers.1.attn.wq_a.weight"
    assert bridge.maybe_modify_loaded_hf_weight(name, {name: weight}) is weight


def _scale_encoding(scale: Any, encoding: str) -> Any:
    if encoding == "float32":
        return scale
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("requires the target training-image Torch with UE8M0 support")
    encoded = scale.to(torch.float8_e8m0fnu)
    return encoded.view(torch.uint8) if encoding == "uint8" else encoded


@pytest.mark.parametrize("scale_encoding", ["e8m0", "uint8"])
def test_dense_fp8_import_uses_32_by_32_tiles(bridge: DeepSeekV41Bridge, scale_encoding: str) -> None:
    name = "layers.1.attn.wq_a.weight"
    weight = torch.ones((64, 64), dtype=torch.float8_e4m3fn)
    scales = torch.tensor([[0.5, 2.0], [4.0, 8.0]])
    state = {name: weight, "layers.1.attn.wq_a.scale": _scale_encoding(scales, scale_encoding)}

    loaded = bridge.maybe_modify_loaded_hf_weight(name, state)

    expected = scales.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1).bfloat16()
    assert loaded.dtype == torch.bfloat16
    assert torch.equal(loaded, expected)


@pytest.mark.parametrize("scale_encoding", ["e8m0", "uint8"])
def test_mxfp4_import_matches_independent_nibble_decode(bridge: DeepSeekV41Bridge, scale_encoding: str) -> None:
    name = "layers.1.ffn.experts.2.w1.weight"
    packed = (torch.arange(64, dtype=torch.uint8).reshape(2, 32) * 3 + 7).contiguous()
    scales = torch.tensor([[0.5, 2.0], [4.0, 8.0]])
    state = {
        name: packed,
        "layers.1.ffn.experts.2.w1.scale": _scale_encoding(scales, scale_encoding),
    }
    # E2M1 low nibble is the first value; this reference does not call Bridge helpers.
    table = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
    unpacked = torch.stack((table[(packed & 15).long()], table[(packed >> 4).long()]), dim=-1).flatten(-2)
    expected = (unpacked * scales.repeat_interleave(32, dim=1)).bfloat16()

    loaded = bridge.maybe_modify_loaded_hf_weight(name, state)

    assert loaded.dtype == torch.bfloat16
    assert loaded.shape == (2, 64)
    assert torch.equal(loaded, expected)


@pytest.mark.parametrize("checkpoint_kind", ["dense_fp8", "expert_fp8", "expert_mxfp4"])
@pytest.mark.parametrize("scale_encoding", ["e8m0", "uint8"])
def test_quantized_export_restores_source_geometry_and_round_trips(
    bridge: DeepSeekV41Bridge, checkpoint_kind: str, scale_encoding: str
) -> None:
    packed = checkpoint_kind == "expert_mxfp4"
    name = "layers.1.attn.wq_a.weight" if checkpoint_kind == "dense_fp8" else "layers.1.ffn.experts.2.w1.weight"
    scale_key = name.removesuffix(".weight") + ".scale"
    weight = torch.full((2, 64) if packed else (64, 64), 4.0, dtype=torch.bfloat16)
    source_scale = _scale_encoding(torch.ones((2, 2)), scale_encoding)
    source_weight = torch.full((2, 32), 0x11, dtype=torch.uint8) if packed else weight.to(torch.float8_e4m3fn)
    source = {name: source_weight, scale_key: source_scale}

    exported = bridge.maybe_modify_converted_hf_weight(SimpleNamespace(weight_dtype=None), {name: weight}, source)

    assert set(exported) == {name, scale_key}
    assert exported[name].shape == source_weight.shape
    assert exported[scale_key].shape == source_scale.shape
    assert exported[scale_key].dtype == source_scale.dtype
    if not packed:
        assert exported[name].dtype == torch.float8_e4m3fn
    assert torch.equal(bridge.maybe_modify_loaded_hf_weight(name, exported), weight)


@pytest.mark.parametrize("freeze_router", [False, True])
def test_provider_router_freeze_preserves_input_gradients(
    checkpoint_config: dict[str, Any], monkeypatch: pytest.MonkeyPatch, freeze_router: bool
) -> None:
    from relax.backends.megatron.model_provider import freeze_model_params
    from relax.models.deepseekv41 import model

    config = DeepSeekV41Config(**checkpoint_config)
    provider = AutoBridge.from_hf_config(config).to_megatron_provider(load_weights=False)
    provider.configure_runtime(Namespace(mtp_num_layers=None))

    # Preserve Megatron parameter names for the generic freeze policy.
    router = torch.nn.Linear(2, 1, bias=False)
    torch.nn.init.ones_(router.weight)

    def init_decoder(self: torch.nn.Module, **kwargs: Any) -> None:
        torch.nn.Module.__init__(self)
        self.decoder = torch.nn.Module()
        layer = torch.nn.Module()
        layer.mlp = torch.nn.Module()
        layer.mlp.router = router
        self.decoder.layers = torch.nn.ModuleList([layer])

    monkeypatch.setattr(model, "get_v41_spec", lambda *args, **kwargs: None)
    monkeypatch.setattr(model.GPTModel, "__init__", init_decoder)
    gpt = model.DeepSeekV41GPTModel(
        provider, vocab_size=128, max_sequence_length=8, pre_process=False, pg_collection=SimpleNamespace()
    )
    freeze_model_params(
        gpt,
        Namespace(
            task_type="causal_lm",
            only_train_params_name_list=None,
            freeze_params_name_list=[r"\.mlp\.router\.weight$"] if freeze_router else None,
        ),
    )

    x = torch.tensor([[2.0, 3.0]], requires_grad=True)
    router(x).sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    if freeze_router:
        assert router.weight.grad is None
    else:
        torch.testing.assert_close(router.weight.grad, x.detach())


def test_provider_rejects_expert_parallel_overlap_at_pp1(checkpoint_config: dict[str, Any]) -> None:
    config = DeepSeekV41Config(**checkpoint_config)
    provider = AutoBridge.from_hf_config(config).to_megatron_provider(load_weights=False)
    provider.pipeline_model_parallel_size = 1
    provider.expert_model_parallel_size = 2
    with pytest.raises(ValueError, match="overlap_moe_expert_parallel_comm"):
        provider.configure_runtime(Namespace(overlap_moe_expert_parallel_comm=True, mtp_num_layers=None))


def test_provider_finalizes_relax_thd_cp_without_core_packing_scheduler() -> None:
    values = {
        "num_layers": 4,
        "hidden_size": 128,
        "num_attention_heads": 8,
        "ffn_hidden_size": 256,
        "q_lora_rank": 64,
        "kv_lora_rank": 512,
        "qk_head_dim": 448,
        "qk_pos_emb_head_dim": 64,
        "v_head_dim": 512,
        "csa_window_size": 128,
        "csa_compress_ratios": [0, 2, 1, 1],
        "bf16": True,
        "params_dtype": torch.bfloat16,
        "hidden_dropout": 0.0,
        "attention_dropout": 0.0,
        "tensor_model_parallel_size": 2,
        "sequence_parallel": True,
        "pipeline_model_parallel_size": 2,
        "context_parallel_size": 2,
        "cp_partition_mode": "contiguous",
        "variable_seq_lengths": True,
        "recompute_granularity": "full",
        "recompute_method": "uniform",
        "recompute_num_layers": 1,
        "v41_qkv_format": "thd",
        "v41_allgather_cp": True,
    }
    provider = DeepSeekV41ModelProvider(**values)
    for _ in range(2):
        provider.finalize()
        validate_execution_config(provider)
        assert provider.cp_partition_mode == "contiguous"
        assert provider.sequence_packing_scheduler is None
        assert provider.context_parallel_size == 2
        assert provider.experimental_attention_variant is None
        assert provider.pipeline_dtype == provider.params_dtype
        assert provider.attention_latent_norm_epsilon == provider.layernorm_epsilon
