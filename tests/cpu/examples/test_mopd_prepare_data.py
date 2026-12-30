# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import sys

import pandas as pd
import pytest

from examples.on_policy_distillation.mopd import prepare_data


def _prepare(tmp_path, monkeypatch, counts, test_ratio):
    entries = []
    for source, count in counts.items():
        path = tmp_path / f"{source}.parquet"
        prompts = [f"{source} {i}" for i in range(count)]
        pd.DataFrame({"prompt": prompts, "label": "0", "data_source": source}).to_parquet(path)
        entries.append({"path": str(path)})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(entries))
    argv = ["prepare_data.py", "--manifest", str(manifest), "--output-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", [*argv, "--test-ratio", str(test_ratio)])
    prepare_data.main()


@pytest.mark.parametrize("test_ratio", [0, 0.1])
def test_training_rows_are_interleaved_by_source(tmp_path, monkeypatch, test_ratio):
    _prepare(tmp_path, monkeypatch, {"text": 120, "image": 40}, test_ratio)

    sources = pd.read_parquet(tmp_path / "train.parquet")["data_source"].tolist()
    assert len(sources) == (144 if test_ratio else 160)
    # Both files hold three text rows per image row.
    assert all(sources[i : i + 4].count("image") == 1 for i in range(0, len(sources), 4))


def test_split_writes_all_files_when_no_training_row_is_left(tmp_path, monkeypatch):
    _prepare(tmp_path, monkeypatch, {"text": 1, "image": 1}, 0.1)

    assert pd.read_parquet(tmp_path / "train.parquet")["data_source"].empty
    assert sorted(pd.read_parquet(tmp_path / "test.parquet")["data_source"]) == ["image", "text"]
