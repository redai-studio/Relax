# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import sys

import pandas as pd
import pytest

from examples.on_policy_distillation.mopd import prepare_data


@pytest.mark.parametrize("test_ratio", [0, 0.1])
def test_training_rows_are_interleaved_by_source(tmp_path, monkeypatch, test_ratio):
    entries = []
    for source, count in {"text": 120, "image": 40}.items():
        path = tmp_path / f"{source}.parquet"
        prompts = [f"{source} {i}" for i in range(count)]
        pd.DataFrame({"prompt": prompts, "label": "0", "data_source": source}).to_parquet(path)
        entries.append({"path": str(path)})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(entries))
    argv = f"prepare_data.py --manifest {manifest} --output-dir {tmp_path} --test-ratio {test_ratio}"
    monkeypatch.setattr(sys, "argv", argv.split())

    prepare_data.main()

    sources = pd.read_parquet(tmp_path / "train.parquet")["data_source"].tolist()
    assert len(sources) == (144 if test_ratio else 160)
    # Both files hold three text rows per image row.
    assert all(sources[i : i + 4].count("image") == 1 for i in range(0, len(sources), 4))
