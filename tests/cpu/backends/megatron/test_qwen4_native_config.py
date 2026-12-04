# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise the native VL config registered by Relax's Qwen4 Bridge."""

import importlib
import json

import pytest


@pytest.fixture
def native_config_module():
    pytest.importorskip("megatron.bridge", exc_type=ImportError)
    return importlib.import_module("relax.models.qwen4.bridge")


def test_qwen4_native_config_preserves_checkpoint_names_and_dimensions(native_config_module, tmp_path):
    from transformers import AutoConfig

    text = {
        "model_type": "qwen4_moe_text",
        "num_hidden_layers": 40,
        "hidden_size": 2048,
        "hc_lowrank": 256,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "ple_layer_ids": [2],
        "eos_token_id": 248044,
        "split_ngram_parts": 128,
        "custom_checkpoint_field": "preserve-me",
    }
    raw = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": text,
        "vision_config": {"model_type": "qwen4_moe_vision", "out_hidden_size": 2048},
    }
    original = json.dumps(raw)
    (tmp_path / "config.json").write_text(original)
    config = AutoConfig.from_pretrained(tmp_path, local_files_only=True)
    config.save_pretrained(tmp_path / "saved")
    restored = AutoConfig.from_pretrained(tmp_path / "saved", local_files_only=True)
    assert restored.model_type == raw["model_type"]
    assert restored.architectures == raw["architectures"]
    for key, expected in text.items():
        assert getattr(restored.text_config, key) == expected
    assert restored.vision_config.model_type == "qwen4_moe_vision"
    assert restored.vision_config.out_hidden_size == 2048
    assert (tmp_path / "config.json").read_text() == original


def test_qwen4_registration_preserves_an_existing_native_implementation(native_config_module, monkeypatch):
    from transformers import AutoConfig, PretrainedConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    class ExistingNativeConfig(PretrainedConfig):
        model_type = "qwen4_moe"

    monkeypatch.setattr(CONFIG_MAPPING, "_extra_content", dict(CONFIG_MAPPING._extra_content))
    AutoConfig.register("qwen4_moe", ExistingNativeConfig, exist_ok=True)
    importlib.reload(native_config_module)
    config = AutoConfig.for_model("qwen4_moe", hidden_size=1024)
    assert isinstance(config, ExistingNativeConfig)
    assert config.hidden_size == 1024
