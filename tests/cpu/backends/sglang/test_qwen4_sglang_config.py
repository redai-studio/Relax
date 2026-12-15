# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise the installed SGLang parser, including its registry reload pass."""

import copy
import importlib.util
import json
import os
import subprocess
import sys

import pytest


@pytest.fixture(scope="module")
def config_module():
    pytest.importorskip("transformers", exc_type=ImportError)
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    names = ("qwen4_moe", "qwen4_moe_text", "qwen4_moe_vision")
    registered = {name: CONFIG_MAPPING[name] for name in names if name in CONFIG_MAPPING}
    pytest.importorskip("sglang", exc_type=ImportError)
    prefix = (
        "sglang.srt.hf_transformers"
        if importlib.util.find_spec("sglang.srt.hf_transformers")
        else "sglang.srt.utils.hf_transformers"
    )
    module = pytest.importorskip(f"{prefix}.config", exc_type=ImportError)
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
    # Layers receive the nested release-text identity, not the outer VL identity.
    from sglang.srt.layers.attention.qwen4_bitwise_tp import uses_qwen4_bitwise_tp
    from sglang.srt.runtime_context import get_context

    with get_context().override_server_args(tp_size=4, enable_deterministic_inference=True):
        assert uses_qwen4_bitwise_tp(config.text_config)
    with get_context().override_server_args(tp_size=4, enable_deterministic_inference=False):
        assert not uses_qwen4_bitwise_tp(config.text_config)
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


def test_sglang_native_qwen4_processor_loads_in_isolated_process(config_module):
    model = os.environ.get("QWEN4_TEST_MODEL_DIR")
    if not model:
        pytest.skip("Set QWEN4_TEST_MODEL_DIR to local native Qwen4 checkpoint/tokenizer/processor files")
    # A fresh interpreter must not inherit Megatron's native config registration.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json
import sys
from pathlib import Path
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

model = Path(sys.argv[1])
original = (model / "config.json").read_bytes()
assert json.loads(original)["model_type"] == "qwen4_moe"
names = ("qwen4_moe", "qwen4_moe_text", "qwen4_moe_vision")
registered = {name: CONFIG_MAPPING[name] for name in names if name in CONFIG_MAPPING}

import importlib
get_config = importlib.import_module(sys.argv[2] + ".config").get_config
get_processor = importlib.import_module(sys.argv[2] + ".processor").get_processor

config = get_config(str(model), trust_remote_code=True)
processor = get_processor(str(model), model_name=str(model), trust_remote_code=True)
assert config.model_type == "qwen4_exp"
assert config.source_model_type == "qwen4_moe"
assert type(processor).__name__ == "Qwen4VLProcessor"
assert processor.tokenizer.encode("<|im_start|>", add_special_tokens=False) == [248045]

from relax.utils.data.data_utils import process_raw_sample

for content in ("Compute 2 + 2.", "Explain the literal <image>, <video>, and <audio> markers."):
    messages = [{"role": "user", "content": content}]
    expected = processor.tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=True
    )
    sample = process_raw_sample(
        {"prompt": messages}, processor.tokenizer, processor,
        prompt_key="prompt", apply_chat_template=True,
        apply_chat_template_kwargs={"enable_thinking": True},
    )
    assert sample.metadata["prompt_token_ids"] == expected
    assert sample.multimodal_inputs is None

assert not any(name == "megatron" or name.startswith("megatron.") for name in sys.modules)
assert {name: CONFIG_MAPPING[name] for name in names if name in CONFIG_MAPPING} == registered
assert (model / "config.json").read_bytes() == original
""",
            model,
            config_module.__package__,
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_no_ple_loader_skips_ple_before_reading_mixed_shard(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from unittest.mock import Mock

    import torch
    from safetensors.torch import save_file
    from sglang.srt.configs.load_config import LoadConfig

    from relax.backends.sglang import qwen_ple_loader

    keep = "model.language_model.layers.1.mlp.weight"
    skip = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    save_file({keep: torch.ones(2), skip: torch.zeros(2)}, tmp_path / "model.safetensors")
    safe_open = qwen_ple_loader.safe_open
    reader = Mock()

    @contextmanager
    def checked_shard(*args, **kwargs):
        with safe_open(*args, **kwargs) as shard:
            reader.keys = shard.keys
            reader.get_tensor = Mock(wraps=shard.get_tensor)
            yield reader

    monkeypatch.setattr(qwen_ple_loader, "safe_open", checked_shard)
    loader = qwen_ple_loader.QwenNoPLELoader(LoadConfig())
    monkeypatch.setattr(
        loader, "_prepare_weights", lambda *a, **kw: (tmp_path, [tmp_path / "model.safetensors"], True)
    )
    weights = dict(loader._get_weights_iterator(loader.Source(str(tmp_path), None)))
    reader.get_tensor.assert_called_once_with(keep)
    torch.testing.assert_close(weights, {keep: torch.ones(2)})
