# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from relax.engine.draft.dataset import DebugFeatureDataset
from relax.engine.draft.evaluate import _accept_draft_round, evaluate_eagle3_draft, propose_eagle3_tokens
from relax.engine.draft.export import load_draft_asset
from relax.engine.draft.feature_contract import hash_target_checkpoint
from relax.engine.draft.feature_extract import (
    extract_eagle3_features,
    load_jsonl_samples,
    load_target_model,
    resolve_target_aux_layers,
)
from relax.engine.draft.target_weights import load_target_lm_head
from relax.entrypoints import eval_eagle3_draft, train_draft
from relax.entrypoints import extract_eagle3_features as extract_eagle3_features_cli


_HIDDEN = 16
_VOCAB = 10
_LAYER_IDS = (1, 3, 5)


def _write_tiny_tokenizer(directory):
    vocab = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "hello": 3,
        "world": 4,
        "answer": 5,
        "is": 6,
        "42": 7,
        "foo": 8,
        "bar": 9,
    }
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<pad>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.decoder = decoders.Fuse()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<pad>",
    )
    fast.save_pretrained(directory)


def _write_tiny_target(directory):
    torch.manual_seed(0)
    directory.mkdir(parents=True, exist_ok=True)
    _write_tiny_tokenizer(directory)
    config = LlamaConfig(
        vocab_size=_VOCAB,
        hidden_size=_HIDDEN,
        intermediate_size=32,
        num_hidden_layers=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=False,
        pad_token_id=0,
    )
    model = LlamaForCausalLM(config)
    with torch.no_grad():
        model.model.norm.weight.copy_(torch.linspace(0.5, 1.5, _HIDDEN))
    model.save_pretrained(directory, safe_serialization=True)
    return model


def _write_data(directory):
    path = directory / "data.jsonl"
    rows = [
        {"prompt": "hello world", "response": "answer is 42"},
        {"prompt": "foo bar", "response": "hello answer 42"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return path


def test_extract_eagle3_features_writes_valid_fixture_and_loads_target_lm_head(tmp_path):
    target_dir = tmp_path / "target"
    model = _write_tiny_target(target_dir)
    data_path = _write_data(tmp_path)
    feature_dir = tmp_path / "features"
    result = extract_eagle3_features(
        target_dir,
        data_path,
        output_dir=feature_dir,
        aux_layer_ids=_LAYER_IDS,
        max_seq_length=32,
        device="cpu",
        model_dtype=torch.float32,
    )
    assert result["written_samples"] == 2
    assert result["skipped_samples"] == 0

    dataset = DebugFeatureDataset(feature_dir)
    assert len(dataset) == 2
    assert dataset.contract.target_layer_ids == _LAYER_IDS
    assert dataset.contract.num_aux_hidden_states == len(_LAYER_IDS)
    assert dataset.contract.target_hidden_size == _HIDDEN
    assert dataset.contract.target_checkpoint_hash == hash_target_checkpoint(target_dir)
    assert dataset.contract.teacher_hidden_normed is True
    assert dataset.target_lm_head() is None

    sample = dataset[0]
    tokenizer = AutoTokenizer.from_pretrained(target_dir)
    prompt_ids = tokenizer.encode("hello world", add_special_tokens=False)
    response_ids = tokenizer.encode("answer is 42", add_special_tokens=False)
    assert sample["input_ids"].tolist() == prompt_ids + response_ids
    assert sample["loss_mask"].tolist() == [0.0] * len(prompt_ids) + [1.0] * len(response_ids)
    assert sample["aux_hidden_states"].shape == (len(prompt_ids) + len(response_ids), _HIDDEN * len(_LAYER_IDS))
    assert sample["teacher_hidden_states"].shape == (len(prompt_ids) + len(response_ids), _HIDDEN)

    with torch.no_grad():
        target_outputs = model(
            input_ids=torch.tensor([sample["input_ids"].tolist()], dtype=torch.long),
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
    np.testing.assert_allclose(
        sample["teacher_hidden_states"],
        target_outputs.hidden_states[-1][0].numpy(),
        atol=1e-5,
        rtol=1e-5,
    )
    projected_teacher = torch.nn.functional.linear(
        torch.from_numpy(sample["teacher_hidden_states"]), model.lm_head.weight.detach().float()
    )
    torch.testing.assert_close(projected_teacher, target_outputs.logits[0], atol=1e-4, rtol=1e-4)

    head = load_target_lm_head(target_dir)
    assert head.shape == (_VOCAB, _HIDDEN)
    np.testing.assert_allclose(head, model.lm_head.weight.detach().to(torch.float32).numpy(), atol=1e-6, rtol=1e-6)


def test_extract_eagle3_features_rejects_invalid_inputs(tmp_path):
    target_dir = tmp_path / "target"
    _write_tiny_target(target_dir)
    data_path = _write_data(tmp_path)
    with pytest.raises(ValueError, match="target_layer_ids|exceed"):
        resolve_target_aux_layers(target_dir, (9,))
    with pytest.raises(ValueError, match="max_seq_length"):
        extract_eagle3_features(
            target_dir,
            data_path,
            output_dir=tmp_path / "features-bad-len",
            max_seq_length=2,
            device="cpu",
        )
    bad_data = tmp_path / "bad.jsonl"
    bad_data.write_text(json.dumps({"other": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="prompt/response or text"):
        extract_eagle3_features(
            target_dir,
            bad_data,
            output_dir=tmp_path / "features-bad-data",
            device="cpu",
        )
    empty_data = tmp_path / "empty.jsonl"
    empty_data.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="contains no samples"):
        load_jsonl_samples(empty_data)


def test_extract_eagle3_features_cli_main_writes_fixture(tmp_path):
    target_dir = tmp_path / "target"
    _write_tiny_target(target_dir)
    data_path = _write_data(tmp_path)
    feature_dir = tmp_path / "cli-features"
    exit_code = extract_eagle3_features_cli.main(
        [
            "--target-checkpoint",
            str(target_dir),
            "--data-path",
            str(data_path),
            "--output-dir",
            str(feature_dir),
            "--aux-layer-ids",
            "1",
            "3",
            "5",
            "--max-seq-length",
            "32",
            "--device",
            "cpu",
        ]
    )
    assert exit_code == 0
    dataset = DebugFeatureDataset(feature_dir)
    assert len(dataset) == 2
    assert dataset.contract.target_layer_ids == _LAYER_IDS


def test_train_and_evaluate_entrypoints_run_on_extracted_features(tmp_path):
    target_dir = tmp_path / "target"
    _write_tiny_target(target_dir)
    data_path = _write_data(tmp_path)
    feature_dir = tmp_path / "features"
    extract_eagle3_features(
        target_dir,
        data_path,
        output_dir=feature_dir,
        aux_layer_ids=_LAYER_IDS,
        max_seq_length=32,
        device="cpu",
        model_dtype=torch.float32,
    )
    output_dir = tmp_path / "draft-asset"
    exit_code = train_draft.main(
        [
            "--draft-algorithm",
            "eagle3",
            "--draft-target-checkpoint",
            str(target_dir),
            "--eagle3-feature-source",
            "debug",
            "--eagle3-debug-feature-dir",
            str(feature_dir),
            "--eagle3-aux-layer-ids",
            "1",
            "3",
            "5",
            "--eagle3-ttt-length",
            "2",
            "--eagle3-ploss-weights",
            "1.0",
            "0.5",
            "--num-steps",
            "1",
            "--batch-size",
            "1",
            "--output-dir",
            str(output_dir),
            "--device",
            "cpu",
            "--seed",
            "3",
        ]
    )
    assert exit_code == 0
    model, config = load_draft_asset(output_dir)
    assert config.target_layer_ids == _LAYER_IDS
    assert config.vocab_size == _VOCAB

    prefix_ids = torch.tensor([[3, 4]], dtype=torch.long)
    aux = torch.randn(1, 2, _HIDDEN * len(_LAYER_IDS))
    proposals = propose_eagle3_tokens(model, prefix_ids, aux, ttt_length=2)
    assert len(proposals) == 2
    assert all(0 <= token_id < _VOCAB for token_id in proposals)
    with pytest.raises(ValueError, match="at least 2 tokens"):
        propose_eagle3_tokens(model, torch.tensor([[3]]), aux[:, :1], ttt_length=2)
    with pytest.raises(ValueError, match="last dim"):
        propose_eagle3_tokens(model, prefix_ids, aux[:, :, :-1], ttt_length=2)

    metrics_path = tmp_path / "metrics.json"
    eval_exit_code = eval_eagle3_draft.main(
        [
            "--target-checkpoint",
            str(target_dir),
            "--draft-asset",
            str(output_dir),
            "--data-path",
            str(data_path),
            "--ttt-length",
            "2",
            "--max-new-tokens",
            "4",
            "--max-samples",
            "1",
            "--device",
            "cpu",
            "--metrics-out",
            str(metrics_path),
        ]
    )
    assert eval_exit_code == 0
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["samples"] == 1
    assert metrics["drafted_tokens"] > 0
    assert 0 <= metrics["accepted_tokens"] <= metrics["drafted_tokens"]
    assert metrics["completion_tokens"] > 0
    assert metrics["verify_rounds"] > 0
    assert 0.0 <= metrics["micro_accept_rate"] <= 1.0
    assert metrics["micro_accept_length"] >= 1.0
    assert metrics["completion_tokens"] <= 4

    direct_metrics = evaluate_eagle3_draft(
        target_dir,
        output_dir,
        data_path,
        ttt_length=2,
        max_new_tokens=2,
        max_samples=1,
        device="cpu",
    )
    assert direct_metrics.samples == 1
    assert direct_metrics.drafted_tokens > 0
    assert direct_metrics.completion_tokens <= 2


def test_load_target_model_only_falls_back_on_dtype_keyword_error(tmp_path, monkeypatch):
    import transformers

    class _FakeTokenizer:
        name_or_path = "fake"

    class _FakeModel(torch.nn.Module):
        def __init__(self, parameter):
            super().__init__()
            self.parameter = torch.nn.Parameter(parameter, requires_grad=True)

    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", staticmethod(lambda *args, **kwargs: _FakeTokenizer())
    )
    calls = []

    def fake_from_pretrained(*args, **kwargs):
        calls.append(dict(kwargs))
        if "dtype" in kwargs:
            raise TypeError("from_pretrained() got an unexpected keyword argument 'dtype'")
        return _FakeModel(torch.zeros(1))

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", staticmethod(fake_from_pretrained))
    model, tokenizer = load_target_model(tmp_path, device="cpu", torch_dtype=torch.float16)
    assert isinstance(tokenizer, _FakeTokenizer)
    assert not model.parameter.requires_grad
    assert calls[0]["dtype"] is torch.float16
    assert calls[1]["torch_dtype"] is torch.float16

    calls.clear()

    def unrelated_error(*args, **kwargs):
        calls.append(dict(kwargs))
        raise TypeError("unrelated initialization failure")

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", staticmethod(unrelated_error))
    with pytest.raises(TypeError, match="unrelated initialization failure"):
        load_target_model(tmp_path, device="cpu", torch_dtype=torch.float16)
    assert len(calls) == 1


def test_accept_draft_round_stops_at_eos_without_bonus_token():
    eos = 2
    new_tokens, accepted, finished = _accept_draft_round([eos, 5], [eos, 7], eos_token_id=eos, budget=4)
    assert new_tokens == [eos]
    assert accepted == 1
    assert finished is True

    new_tokens, accepted, finished = _accept_draft_round([5, eos, 6], [5, eos, 9], eos_token_id=eos, budget=4)
    assert new_tokens == [5, eos]
    assert accepted == 2
    assert finished is True

    new_tokens, accepted, finished = _accept_draft_round([5], [5, eos], eos_token_id=eos, budget=4)
    assert new_tokens == [5, eos]
    assert accepted == 1
    assert finished is True

    new_tokens, accepted, finished = _accept_draft_round([5], [5, 7], eos_token_id=eos, budget=4)
    assert new_tokens == [5, 7]
    assert accepted == 1
    assert finished is False

    new_tokens, accepted, finished = _accept_draft_round([5, 6], [7, 8], eos_token_id=eos, budget=4)
    assert new_tokens == [7]
    assert accepted == 0
    assert finished is False

    new_tokens, accepted, finished = _accept_draft_round([5], [5, 7], eos_token_id=eos, budget=1)
    assert new_tokens == [5]
    assert accepted == 1
    assert finished is False
