# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise the installed SGLang parser, including its registry reload pass."""

import copy
import json

import pytest


@pytest.fixture(scope="module")
def config_module():
    pytest.importorskip("transformers", exc_type=ImportError)
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    names = ("qwen4_moe", "qwen4_moe_text", "qwen4_moe_vision")
    registered = {name: CONFIG_MAPPING[name] for name in names if name in CONFIG_MAPPING}
    module = pytest.importorskip("sglang.srt.utils.hf_transformers.config", exc_type=ImportError)
    assert {name: CONFIG_MAPPING[name] for name in names if name in CONFIG_MAPPING} == registered
    return module


@pytest.mark.parametrize(
    "text_only,tie_word_embeddings",
    [
        pytest.param(False, False, id="multimodal"),
        pytest.param(True, False, id="text-untied"),
        pytest.param(True, True, id="text-tied"),
    ],
)
def test_sglang_native_qwen4_loads_without_rewriting_checkpoint(
    config_module, tmp_path, text_only, tie_word_embeddings
):
    text = {
        "model_type": "qwen4_moe_text",
        "num_hidden_layers": 40,
        "hidden_size": 2048,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "hc_lowrank": 256,
        "ple_layer_ids": [2],
        "split_ngram_parts": 128,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25},
    }
    raw = (
        {**text, "architectures": ["Qwen4MoeForCausalLM"], "tie_word_embeddings": tie_word_embeddings}
        if text_only
        else {
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": text,
            "vision_config": {"model_type": "qwen4_moe_vision", "out_hidden_size": 2048},
        }
    )
    original = json.dumps(raw)
    (tmp_path / "config.json").write_text(original)
    config = config_module.get_config(str(tmp_path), trust_remote_code=False)
    assert config.model_type == "qwen4_exp"
    assert config.source_model_type == raw["model_type"]
    assert config.architectures == ["Qwen4ExpForConditionalGeneration"]
    assert config.text_config.model_type == "qwen4_exp_text"
    for key in (
        "hidden_size",
        "num_hidden_layers",
        "hc_lowrank",
        "num_experts",
        "num_experts_per_tok",
        "split_ngram_parts",
    ):
        assert getattr(config.text_config, key) == text[key]
    assert config.text_config.layers_block_type == (["linear_attention"] * 3 + ["attention"]) * 10
    assert config.text_config.rope_theta == 10000000
    assert config.text_config.partial_rotary_factor == 0.25
    if text_only:
        assert config.language_model_only is True
        assert config.tie_word_embeddings is tie_word_embeddings
        assert config.text_config.tie_word_embeddings is tie_word_embeddings
    else:
        assert config.vision_config.model_type == "qwen4_exp"
        assert config.vision_config.out_hidden_size == 2048
    assert (tmp_path / "config.json").read_text() == original

    # Direct conversion must not modify the caller's nested config dictionaries.
    from sglang.srt.configs.qwen4_exp import Qwen4MoeConfig, Qwen4MoeTextConfig

    reference = copy.deepcopy(raw)
    adapter = Qwen4MoeTextConfig if text_only else Qwen4MoeConfig
    adapter.from_dict(raw)
    assert raw == reference
