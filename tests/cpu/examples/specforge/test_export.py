# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import errno
import json
import os
import shutil
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from examples.specforge.training.dspark_v4.bundle import bundle, quant_fp4_packed


def test_fp4_packed_rounds_midpoints_to_even():
    # A maximum of 6 fixes the scale at 1. The first value occupies the low nibble.
    values = torch.tensor([[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0]], dtype=torch.bfloat16)
    packed, _ = quant_fp4_packed(values.repeat(1, 4))
    assert packed[0, :4].tolist() == [0x20, 0x42, 0x64, 0x76]


@pytest.fixture
def official_bundle_inputs(tmp_path):
    snapshot = tmp_path / "snapshot"
    blobs = tmp_path / "blobs"
    draft = tmp_path / "draft"
    for directory in (snapshot, blobs, draft):
        directory.mkdir()
    target = torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16)
    trained = {
        "mtp.0.proj.weight": torch.tensor([[5, 6], [7, 8]], dtype=torch.bfloat16),
        "mtp.0.attn_sink": torch.tensor([0.25, -0.5]),
    }
    save_file({"embed.weight": target}, blobs / "target.safetensors")
    (blobs / "config.json").write_text('{"model_type": "deepseek_v4"}\n')
    # HF snapshots use relative symlinks into the blob store.
    for name in ("target.safetensors", "config.json"):
        (snapshot / name).symlink_to(Path("../blobs") / name)
    save_file({key: torch.zeros_like(value) for key, value in trained.items()}, snapshot / "mtp.safetensors")
    index = {"weight_map": {"embed.weight": "target.safetensors", **{key: "mtp.safetensors" for key in trained}}}
    (snapshot / "model.safetensors.index.json").write_text(json.dumps(index))
    save_file(trained, draft / "model.safetensors")
    return snapshot, draft, target, trained


def test_official_bundle_rejects_snapshot_alias(official_bundle_inputs, tmp_path):
    snapshot, draft, _, _ = official_bundle_inputs
    output = tmp_path / "bundle"
    output.symlink_to(snapshot, target_is_directory=True)
    before = {path: path.read_bytes() for path in snapshot.iterdir()}
    with pytest.raises(ValueError, match="snapshot"):
        bundle(str(draft), str(output), str(snapshot))
    assert {path: path.read_bytes() for path in snapshot.iterdir()} == before


def test_official_bundle_preserves_source_shard_in_output(official_bundle_inputs):
    snapshot, draft, target, _ = official_bundle_inputs
    shard = (snapshot / "target.safetensors").resolve()
    bundle(str(draft), str(shard.parent), str(snapshot))
    torch.testing.assert_close(load_file(shard)["embed.weight"], target)


@pytest.mark.parametrize("cross_device", [False, True])
def test_official_bundle_preserves_weights_without_snapshot_links(
    official_bundle_inputs, tmp_path, monkeypatch, cross_device
):
    snapshot, draft, target, trained = official_bundle_inputs
    output = tmp_path / "bundle"
    output.mkdir()
    stale = tmp_path / "stale.json"
    stale.write_text("stale output")
    (output / "config.json").symlink_to(stale)
    (output / "target.safetensors").symlink_to(tmp_path / "missing")
    if cross_device:

        def cross_device_link(src, dst):
            raise OSError(errno.EXDEV, "Invalid cross-device link", src, dst)

        monkeypatch.setattr(os, "link", cross_device_link)
    source_stat = (snapshot / "target.safetensors").stat()
    bundle(str(draft), str(output), str(snapshot))
    assert stale.read_text() == "stale output"
    for name in ("target.safetensors", "config.json", "model.safetensors.index.json"):
        assert not (output / name).is_symlink()
        assert (output / name).read_bytes() == (snapshot / name).read_bytes()
    output_stat = (output / "target.safetensors").stat()
    same_inode = (output_stat.st_dev, output_stat.st_ino) == (source_stat.st_dev, source_stat.st_ino)
    assert same_inode is (not cross_device)
    # The emitted index must remain usable after the HF snapshot and blobs disappear.
    shutil.rmtree(snapshot)
    shutil.rmtree(tmp_path / "blobs")
    index = json.loads((output / "model.safetensors.index.json").read_text())["weight_map"]
    expected = {"embed.weight": target, **trained}
    assert set(index) == set(expected)
    for key, value in expected.items():
        actual = load_file(output / index[key])[key]
        torch.testing.assert_close(actual, value, rtol=0, atol=0)


def test_official_bundle_propagates_non_cross_device_link_errors(official_bundle_inputs, tmp_path, monkeypatch):
    snapshot, draft, _, _ = official_bundle_inputs
    output = tmp_path / "bundle"

    def denied_link(src, dst):
        raise OSError(errno.EACCES, "Permission denied", src, dst)

    monkeypatch.setattr(os, "link", denied_link)
    with pytest.raises(OSError) as caught:
        bundle(str(draft), str(output), str(snapshot))
    assert caught.value.errno == errno.EACCES
    assert not (output / "target.safetensors").exists()
