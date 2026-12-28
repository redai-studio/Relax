# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
from pathlib import Path

import numpy as np
import pytest

from relax.engine.draft.dataset import (
    DebugFeatureDataset,
    collate_debug_samples,
    save_debug_feature_dataset,
)
from relax.engine.draft.feature_contract import FeatureContract, hash_target_checkpoint


_HIDDEN = 8
_AUX_LAYERS = 3
_VOCAB = 11


def _contract(target_hash="target-hash"):
    return FeatureContract(
        target_checkpoint_hash=target_hash,
        target_layer_ids=(1, 3, 5),
        target_hidden_size=_HIDDEN,
        num_aux_hidden_states=_AUX_LAYERS,
        dtype="float32",
    )


def _sample(sample_id, length, *, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "id": sample_id,
        "input_ids": rng.integers(0, _VOCAB, size=length, dtype=np.int64),
        "loss_mask": rng.integers(0, 2, size=length).astype(np.float32),
        "aux_hidden_states": rng.standard_normal((length, _HIDDEN * _AUX_LAYERS)).astype(np.float32),
        "teacher_hidden_states": rng.standard_normal((length, _HIDDEN)).astype(np.float32),
    }


def test_debug_feature_dataset_roundtrips_samples_and_target_head(tmp_path):
    root = tmp_path / "features"
    samples = [_sample("a", 3, seed=1), _sample("b", 5, seed=2), _sample("c", 2, seed=3)]
    head = np.random.default_rng(4).standard_normal((_VOCAB, _HIDDEN)).astype(np.float32)
    contract = _contract()
    save_debug_feature_dataset(
        root,
        contract,
        samples,
        shard_max_samples=2,
        target_lm_head=head,
    )

    dataset = DebugFeatureDataset(root, expected_contract=contract)
    assert len(dataset) == 3
    assert dataset.sample_ids == ["a", "b", "c"]
    assert dataset.contract.identity() == contract.identity()
    for source in samples:
        loaded = dataset[dataset.sample_ids.index(source["id"])]
        np.testing.assert_array_equal(loaded["input_ids"], source["input_ids"])
        np.testing.assert_array_equal(loaded["loss_mask"], source["loss_mask"])
        np.testing.assert_allclose(loaded["aux_hidden_states"], source["aux_hidden_states"])
        np.testing.assert_allclose(loaded["teacher_hidden_states"], source["teacher_hidden_states"])
        assert loaded["attention_mask"].all()
    np.testing.assert_allclose(dataset.target_lm_head(), head)

    batches = list(dataset.iter_batches(batch_size=2, shuffle=False))
    assert len(batches) == 2
    first = batches[0]
    assert first["input_ids"].shape == (2, 5)
    assert first["aux_hidden_states"].shape == (2, 5, _HIDDEN * _AUX_LAYERS)
    assert first["attention_mask"][0].tolist() == [True, True, True, False, False]
    assert first["attention_mask"][1].all()
    assert first["input_ids"][0, 3:].tolist() == [0, 0]
    assert first["loss_mask"][0, 3:].tolist() == [0.0, 0.0]


def test_debug_feature_dataset_rejects_contract_mismatch(tmp_path):
    root = tmp_path / "features"
    save_debug_feature_dataset(root, _contract("hash-a"), [_sample("a", 3)])
    mismatched_layer_contract = FeatureContract(
        target_checkpoint_hash="hash-a",
        target_layer_ids=(1, 3, 6),
        target_hidden_size=_HIDDEN,
        num_aux_hidden_states=_AUX_LAYERS,
        dtype="float32",
    )
    with pytest.raises(ValueError, match="Incompatible EAGLE-3 feature contract"):
        DebugFeatureDataset(root, expected_contract=mismatched_layer_contract)
    with pytest.raises(ValueError, match="target_checkpoint_hash"):
        DebugFeatureDataset(root, expected_contract=_contract("hash-b"))


def test_debug_feature_dataset_rejects_invalid_samples_and_directories(tmp_path):
    root = tmp_path / "features"
    duplicated = [_sample("dup", 2, seed=1), _sample("dup", 3, seed=2)]
    with pytest.raises(ValueError, match="Duplicate feature sample id"):
        save_debug_feature_dataset(root, _contract(), duplicated)
    bad_shape = _sample("bad", 3)
    bad_shape["aux_hidden_states"] = bad_shape["aux_hidden_states"][:, :-1]
    with pytest.raises(ValueError, match="aux_hidden_states shape"):
        save_debug_feature_dataset(root, _contract(), [bad_shape])
    bad_head = np.zeros((_VOCAB, _HIDDEN + 1), dtype=np.float32)
    with pytest.raises(ValueError, match="target_lm_head"):
        save_debug_feature_dataset(root, _contract(), [_sample("ok", 2)], target_lm_head=bad_head)

    ok_root = tmp_path / "ok-features"
    save_debug_feature_dataset(ok_root, _contract(), [_sample("a", 2)])
    with pytest.raises(FileExistsError):
        save_debug_feature_dataset(ok_root, _contract(), [_sample("b", 2)])


def test_debug_feature_dataset_detects_corrupted_index_length(tmp_path):
    root = tmp_path / "features"
    save_debug_feature_dataset(root, _contract(), [_sample("a", 4)])
    index_path = Path(root) / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["samples"][0]["length"] += 1
    index_path.write_text(json.dumps(index), encoding="utf-8")
    dataset = DebugFeatureDataset(root)
    with pytest.raises(ValueError, match="differs from index length"):
        dataset[0]


def test_collate_debug_samples_pads_variable_lengths():
    samples = [_sample("a", 2, seed=1), _sample("b", 4, seed=2)]
    for sample in samples:
        if sample["id"] == "a":
            sample["attention_mask"] = np.array([1, 0], dtype=bool)
        else:
            sample["attention_mask"] = np.array([1, 1, 1, 0], dtype=bool)
    batch = collate_debug_samples(samples)
    assert batch["input_ids"].shape == (2, 4)
    assert batch["attention_mask"].tolist() == [
        [True, False, False, False],
        [True, True, True, False],
    ]
    np.testing.assert_array_equal(batch["input_ids"][0, 2:], [0, 0])


def test_hash_target_checkpoint_distinguishes_same_header_payloads(tmp_path):
    import torch
    from safetensors.numpy import load_file, save_file
    from safetensors.torch import save_file as save_torch_safetensors

    def write_checkpoint(name, value):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "config.json").write_text('{"hidden_size": 4}', encoding="utf-8")
        save_torch_safetensors(
            {"model.embed_tokens.weight": torch.full((4, 4), value)},
            str(directory / "model.safetensors"),
        )
        return directory

    zeros_dir = write_checkpoint("zeros", 0.0)
    ones_dir = write_checkpoint("ones", 1.0)
    assert hash_target_checkpoint(zeros_dir) != hash_target_checkpoint(ones_dir)

    fixture = tmp_path / "fixture"
    save_debug_feature_dataset(fixture, _contract(), [_sample("a", 2)])
    shard_path = fixture / "shard-00000.safetensors"
    shard = load_file(str(shard_path))
    shard["a.aux_hidden_states"] = shard["a.aux_hidden_states"].astype(np.float16)
    save_file(shard, str(shard_path))
    dataset = DebugFeatureDataset(fixture)
    with pytest.raises(ValueError, match="dtype"):
        dataset[0]


def test_feature_contract_requires_boolean_teacher_norm_flag():
    export = _contract().to_dict()
    for bad_value in ("false", 0, None):
        bad = dict(export)
        bad["teacher_hidden_normed"] = bad_value
        with pytest.raises(ValueError, match="teacher_hidden_normed must be a bool"):
            FeatureContract.from_dict(bad)
    missing = dict(export)
    missing.pop("teacher_hidden_normed")
    with pytest.raises(ValueError, match="missing fields"):
        FeatureContract.from_dict(missing)
    unsorted = _contract().to_dict()
    unsorted["target_layer_ids"] = [5, 3, 1]
    with pytest.raises(ValueError, match="strictly increasing"):
        FeatureContract.from_dict(unsorted)
