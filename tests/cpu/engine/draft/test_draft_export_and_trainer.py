# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json

import numpy as np
import pytest
import torch
from safetensors.torch import save_file as save_torch_safetensors

from relax.engine.draft.dataset import DebugFeatureDataset, save_debug_feature_dataset
from relax.engine.draft.export import export_draft_asset, load_draft_asset
from relax.engine.draft.feature_contract import FeatureContract, hash_target_checkpoint
from relax.engine.draft.init_weights import seed_draft_model_from_target
from relax.engine.draft.target_weights import load_target_embedding, load_target_lm_head_tensor
from relax.engine.draft.trainer import run_local_draft_training
from relax.entrypoints import train_draft
from relax.models.eagle3.config import Eagle3DraftConfig
from relax.models.eagle3.loss import Eagle3TTTModel
from relax.models.eagle3.model import Eagle3DraftModel


_HIDDEN = 16
_VOCAB = 17
_AUX_LAYERS = 3
_LAYER_IDS = (1, 3, 5)


def _config():
    return Eagle3DraftConfig(
        hidden_size=_HIDDEN,
        target_hidden_size=_HIDDEN,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=_VOCAB,
        target_layer_ids=_LAYER_IDS,
        num_aux_hidden_states=_AUX_LAYERS,
        target_num_hidden_layers=8,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
    )


def _contract(target_hash):
    return FeatureContract(
        target_checkpoint_hash=target_hash,
        target_layer_ids=_LAYER_IDS,
        target_hidden_size=_HIDDEN,
        num_aux_hidden_states=_AUX_LAYERS,
        dtype="float32",
    )


def _fixture_samples():
    samples = []
    for index, length in enumerate((5, 6)):
        rng = np.random.default_rng(index)
        samples.append(
            {
                "id": f"sample-{index}",
                "input_ids": rng.integers(0, _VOCAB, size=length, dtype=np.int64),
                "loss_mask": np.ones(length, dtype=np.float32),
                "aux_hidden_states": rng.standard_normal((length, _HIDDEN * _AUX_LAYERS)).astype(np.float32),
                "teacher_hidden_states": rng.standard_normal((length, _HIDDEN)).astype(np.float32),
            }
        )
    return samples


def test_export_draft_asset_roundtrip(tmp_path):
    torch.manual_seed(0)
    config = _config()
    model = Eagle3DraftModel(config)
    output_dir = tmp_path / "draft-asset"
    artifacts = export_draft_asset(
        model,
        config,
        output_dir,
        provenance={"feature_contract_identity": "abc", "ttt_length": 2},
    )
    assert all(path.is_file() for path in artifacts.values())
    exported_config = json.loads(artifacts["config"].read_text(encoding="utf-8"))
    assert exported_config["architectures"] == ["LlamaForCausalLMEagle3"]
    assert exported_config["target_layer_ids"] == list(_LAYER_IDS)
    provenance = json.loads(artifacts["provenance"].read_text(encoding="utf-8"))
    assert provenance["format"] == "relax-eagle3-draft-v1"
    assert provenance["provenance"]["ttt_length"] == 2

    loaded_model, loaded_config = load_draft_asset(output_dir)
    assert loaded_config == config
    for (name, expected), (_, actual) in zip(
        model.state_dict().items(),
        loaded_model.state_dict().items(),
        strict=True,
    ):
        assert name != ""
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_run_local_draft_training_updates_parameters(tmp_path):
    root = tmp_path / "features"
    save_debug_feature_dataset(
        root,
        _contract("target-hash"),
        _fixture_samples(),
        target_lm_head=np.random.default_rng(3).standard_normal((_VOCAB, _HIDDEN)).astype(np.float32),
    )
    dataset = DebugFeatureDataset(root)
    torch.manual_seed(4)
    draft = Eagle3DraftModel(_config())
    initial_fc = draft.fc.weight.detach().clone()
    model = Eagle3TTTModel(draft, ttt_length=2, ploss_weights=(1.0, 0.5), target_cache="logits")
    messages = []
    history = run_local_draft_training(
        dataset,
        model,
        torch.from_numpy(dataset.target_lm_head()),
        steps=2,
        batch_size=2,
        learning_rate=1e-2,
        seed=5,
        log_interval=1,
        log_fn=messages.append,
    )
    assert len(history) == 2
    assert len(messages) == 2
    assert all(torch.isfinite(torch.tensor(entry["loss"])) for entry in history)
    assert all(torch.isfinite(torch.tensor(entry["plosses"])).all() for entry in history)
    assert not torch.allclose(draft.fc.weight.detach(), initial_fc)


def _write_target_checkpoint(directory, *, hidden_size=_HIDDEN, num_layers=8, vocab_size=_VOCAB):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(
        json.dumps(
            {
                "hidden_size": hidden_size,
                "num_hidden_layers": num_layers,
                "vocab_size": vocab_size,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "intermediate_size": 32,
                "max_position_embeddings": 64,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
            }
        ),
        encoding="utf-8",
    )
    generator = torch.Generator().manual_seed(11)
    tensors = {
        "model.embed_tokens.weight": torch.randn(vocab_size, hidden_size, generator=generator),
        "lm_head.weight": torch.randn(vocab_size, hidden_size, generator=generator),
    }
    save_torch_safetensors(tensors, str(directory / "model.safetensors"))


def test_load_target_weights_falls_back_to_tied_embedding(tmp_path):
    tied_dir = tmp_path / "tied"
    tied_dir.mkdir()
    embedding = torch.randn(_VOCAB, _HIDDEN, generator=torch.Generator().manual_seed(3))
    save_torch_safetensors({"model.embed_tokens.weight": embedding}, str(tied_dir / "model.safetensors"))
    torch.testing.assert_close(load_target_lm_head_tensor(tied_dir), embedding, atol=0, rtol=0)
    torch.testing.assert_close(load_target_embedding(tied_dir), embedding, atol=0, rtol=0)

    unrelated_dir = tmp_path / "unrelated"
    unrelated_dir.mkdir()
    save_torch_safetensors({"unrelated.weight": torch.zeros(1)}, str(unrelated_dir / "model.safetensors"))
    with pytest.raises(KeyError, match="no lm_head.weight or embed_tokens.weight"):
        load_target_lm_head_tensor(unrelated_dir)


def test_seed_draft_model_from_target_copies_and_freezes_embedding_and_optional_head(tmp_path):
    target_dir = tmp_path / "target"
    _write_target_checkpoint(target_dir)
    embedding = load_target_embedding(target_dir)
    lm_head = load_target_lm_head_tensor(target_dir)
    config = _config()

    model = Eagle3DraftModel(config)
    assert model.embed_tokens.weight.requires_grad
    result = seed_draft_model_from_target(model, target_dir, freeze_lm_head=False)
    assert result == {"embedding_frozen": True, "lm_head_frozen": False}
    torch.testing.assert_close(model.embed_tokens.weight, embedding, atol=0, rtol=0)
    assert not model.embed_tokens.weight.requires_grad
    assert model.lm_head.weight.requires_grad

    seeded = Eagle3DraftModel(config)
    result = seed_draft_model_from_target(seeded, target_dir, freeze_lm_head=True)
    assert result == {"embedding_frozen": True, "lm_head_frozen": True}
    torch.testing.assert_close(seeded.embed_tokens.weight, embedding, atol=0, rtol=0)
    torch.testing.assert_close(seeded.lm_head.weight, lm_head, atol=0, rtol=0)
    assert not seeded.embed_tokens.weight.requires_grad
    assert not seeded.lm_head.weight.requires_grad

    mismatched_dir = tmp_path / "target-mismatch"
    _write_target_checkpoint(mismatched_dir, hidden_size=_HIDDEN + 8)
    with pytest.raises(ValueError, match="embedding shape"):
        seed_draft_model_from_target(Eagle3DraftModel(config), mismatched_dir)


def test_train_draft_entrypoint_runs_debug_fixture(tmp_path):
    target_dir = tmp_path / "target"
    _write_target_checkpoint(target_dir)
    feature_dir = tmp_path / "features"
    save_debug_feature_dataset(
        feature_dir,
        _contract(hash_target_checkpoint(target_dir)),
        _fixture_samples(),
        target_lm_head=np.random.default_rng(6).standard_normal((_VOCAB, _HIDDEN)).astype(np.float32),
    )
    output_dir = tmp_path / "exported-draft"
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
            "2",
            "--batch-size",
            "1",
            "--output-dir",
            str(output_dir),
            "--device",
            "cpu",
            "--seed",
            "7",
        ]
    )
    assert exit_code == 0
    model, config = load_draft_asset(output_dir)
    assert config.target_layer_ids == _LAYER_IDS
    assert model.config == config
    provenance = json.loads((output_dir / "eagle3_provenance.json").read_text(encoding="utf-8"))
    assert provenance["provenance"]["num_steps"] == 2
    assert provenance["provenance"]["final_loss"] is not None
    assert np.isfinite(provenance["provenance"]["final_loss"])


def test_train_draft_entrypoint_rejects_feature_contract_mismatch(tmp_path):
    target_dir = tmp_path / "target"
    _write_target_checkpoint(target_dir)
    feature_dir = tmp_path / "features-bad-contract"
    save_debug_feature_dataset(
        feature_dir,
        _contract("not-the-target-hash"),
        _fixture_samples(),
        target_lm_head=np.random.default_rng(8).standard_normal((_VOCAB, _HIDDEN)).astype(np.float32),
    )
    with pytest.raises(ValueError, match="Incompatible EAGLE-3 feature contract"):
        train_draft.main(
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
                "--output-dir",
                str(tmp_path / "exported-draft-bad"),
            ]
        )


def test_load_target_weights_prefers_exact_keys_over_suffix_matches(tmp_path):
    mixed_dir = tmp_path / "mixed"
    mixed_dir.mkdir()
    language_embedding = torch.randn(_VOCAB, _HIDDEN, generator=torch.Generator().manual_seed(1))
    audio_embedding = torch.randn(_VOCAB, _HIDDEN, generator=torch.Generator().manual_seed(2))
    mlp_output = torch.randn(_HIDDEN, _VOCAB, generator=torch.Generator().manual_seed(3))
    save_torch_safetensors(
        {
            "model.language_model.embed_tokens.weight": language_embedding,
            "audio.embed_tokens.weight": audio_embedding,
            "model.layers.0.mlp.output.weight": mlp_output,
        },
        str(mixed_dir / "model.safetensors"),
    )
    torch.testing.assert_close(load_target_embedding(mixed_dir), language_embedding, atol=0, rtol=0)
    torch.testing.assert_close(load_target_lm_head_tensor(mixed_dir), language_embedding, atol=0, rtol=0)

    ambiguous_dir = tmp_path / "ambiguous"
    ambiguous_dir.mkdir()
    save_torch_safetensors(
        {
            "audio.embed_tokens.weight": audio_embedding,
            "vision.embed_tokens.weight": torch.zeros(_VOCAB, _HIDDEN),
        },
        str(ambiguous_dir / "model.safetensors"),
    )
    with pytest.raises(ValueError, match="ambiguous"):
        load_target_embedding(ambiguous_dir)


def test_train_draft_entrypoint_seed_controls_model_initialization(tmp_path):
    target_dir = tmp_path / "target"
    _write_target_checkpoint(target_dir)
    feature_dir = tmp_path / "features-seeded"
    save_debug_feature_dataset(
        feature_dir,
        _contract(hash_target_checkpoint(target_dir)),
        _fixture_samples(),
        target_lm_head=np.random.default_rng(9).standard_normal((_VOCAB, _HIDDEN)).astype(np.float32),
    )
    outputs = []
    for run_index in range(2):
        output_dir = tmp_path / f"seeded-draft-{run_index}"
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
                "7",
            ]
        )
        assert exit_code == 0
        outputs.append(load_draft_asset(output_dir)[0])
    first_state = outputs[0].state_dict()
    second_state = outputs[1].state_dict()
    for name, expected in first_state.items():
        torch.testing.assert_close(second_state[name], expected, atol=0, rtol=0)
