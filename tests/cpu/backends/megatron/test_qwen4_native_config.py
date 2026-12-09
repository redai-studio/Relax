# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise the native VL config registered by Relax's Qwen4 Bridge."""

import importlib
import json
import os
from argparse import Namespace
from pathlib import Path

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


def test_qwen4_native_megatron_tokenizer_builder_preserves_token_ids(native_config_module):
    model = os.environ.get("QWEN4_TEST_MODEL_DIR")
    if not model:
        pytest.skip("Set QWEN4_TEST_MODEL_DIR to local native Qwen4 checkpoint/tokenizer files")
    from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer
    from transformers import AutoTokenizer

    config_path = Path(model) / "config.json"
    original = config_path.read_bytes()
    assert json.loads(original)["model_type"] == "qwen4_moe"
    args = Namespace(
        tokenizer_type="HuggingFaceTokenizer",
        tokenizer_model=model,
        chat_template=None,
        vocab_file=None,
        merge_file=None,
        special_tokens=None,
        tokenizer_hf_no_use_fast=False,
        trust_remote_code=True,
        tokenizer_hf_no_include_special_tokens=False,
        use_gigatoken=False,
        metadata_path=None,
        pad_vocab_size=False,
    )
    tokenizer = build_tokenizer(args)
    reference = AutoTokenizer.from_pretrained(model, trust_remote_code=True, local_files_only=True)
    text = "<|im_start|>user\nCompute 2 + 2.<|im_end|>\n<|im_start|>assistant\n<think>\n"
    expected = reference.encode(text, add_special_tokens=False)
    assert tokenizer.tokenize(text) == expected
    assert tokenizer.eod == reference.eos_token_id
    assert config_path.read_bytes() == original

    # The checkpoint ships custom tokenizer code; Megatron must forward the trust flag.
    args.trust_remote_code = False
    with pytest.raises(ValueError, match="trust_remote_code"):
        build_tokenizer(args)


def test_qwen4_native_media_ids_reach_ple(native_config_module, monkeypatch):
    """PLE consumes model IDs, never SGLang's transport hashes or vocab
    padding."""
    import torch
    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.text_model import Qwen3VLGPTModel
    from megatron.core.transformer.custom_layers import batch_invariant_kernels

    from relax.models.qwen4.provider import Qwen4MoeVLMoEModelProvider

    monkeypatch.setattr(batch_invariant_kernels, "is_batch_invariant_mode_enabled", lambda: True)
    provider = object.__new__(Qwen4MoeVLMoEModelProvider)
    provider.vocab_size = 32
    provider.ple_layer_ids = [2]
    provider.configure_runtime(Namespace(advantage_estimator="grpo", loss_type="policy_loss"))

    model = object.__new__(Qwen3VLGPTModel)
    torch.nn.Module.__init__(model)
    model.config = provider
    # Isolate embeddings/attention; execute the real text forward's PLE input boundary.
    model._preprocess = lambda **kwargs: (None, None, None, None, None)
    captured = []
    model._prepare_per_layer_embeddings = lambda ids, packed, inference: captured.append(ids.clone())

    class StopBeforeDecoder(Exception):
        pass

    def stop_decoder(**kwargs):
        raise StopBeforeDecoder

    model.decoder = stop_decoder
    # Distinct image/video IDs, repeated image slots, and an unconsumed literal ID.
    tokens = torch.tensor([[3, 11, 11, 4, 12, 5, 11]], dtype=torch.long)
    original = tokens.clone()
    media = torch.tensor([[False, True, True, False, True, False, False]])
    with pytest.raises(StopBeforeDecoder):
        model(input_ids=tokens, position_ids=None, attention_mask=None, visual_pos_masks=media)
    assert len(captured) == 1
    assert torch.equal(captured[0], original)
    assert torch.equal(tokens, original)
