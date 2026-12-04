# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Load and round-trip the actual patched HF configs without model
allocation."""

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest


@pytest.fixture
def native_configs(monkeypatch):
    transformers = pytest.importorskip("transformers", exc_type=ImportError)
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    source = os.environ.get("RELAX_MEGATRON_ROOT")
    if source:
        paths = [Path(source) / "megatron"]
    else:
        spec = importlib.util.find_spec("megatron")
        paths = [Path(path) for path in (spec.submodule_search_locations if spec else ())]
    relative = "bridge/models/qwen/qwen4_moe_config.py"
    path = next((root / relative for root in paths if (root / relative).is_file()), None)
    if path is None:
        pytest.skip("Requires the native Qwen4 Megatron runtime patch")
    # Isolate global registration while executing the production config module.
    monkeypatch.setattr(CONFIG_MAPPING, "_extra_content", dict(CONFIG_MAPPING._extra_content))
    for name in ("qwen4_moe", "qwen4_moe_text", "qwen4_moe_vision"):
        CONFIG_MAPPING._extra_content.pop(name, None)
    spec = importlib.util.spec_from_file_location("qwen4_native_config_under_test", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return transformers.AutoConfig, module


@pytest.mark.parametrize("text_only", [False, True])
def test_qwen4_native_config_preserves_checkpoint_names_and_dimensions(native_configs, tmp_path, text_only):
    auto_config, _ = native_configs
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
    raw = (
        {**text, "architectures": ["Qwen4MoeForCausalLM"]}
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
    config = auto_config.from_pretrained(tmp_path, local_files_only=True)
    config.save_pretrained(tmp_path / "saved")
    restored = auto_config.from_pretrained(tmp_path / "saved", local_files_only=True)
    assert restored.model_type == raw["model_type"]
    assert restored.architectures == raw["architectures"]
    restored_text = restored if text_only else restored.text_config
    for key, expected in text.items():
        assert getattr(restored_text, key) == expected
    if not text_only:
        assert restored.vision_config.model_type == "qwen4_moe_vision"
        assert restored.vision_config.out_hidden_size == 2048
    assert (tmp_path / "config.json").read_text() == original


def test_qwen4_registration_preserves_an_existing_native_implementation(native_configs):
    auto_config, module = native_configs

    class ExistingNativeConfig(module.Qwen4MoeTextConfig):
        pass

    auto_config.register("qwen4_moe_text", ExistingNativeConfig, exist_ok=True)
    module.register_qwen4_moe_configs()
    config = auto_config.for_model("qwen4_moe_text", hidden_size=1024)
    assert isinstance(config, ExistingNativeConfig)
    assert config.hidden_size == 1024
