# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import errno
from pathlib import Path
from types import SimpleNamespace

import pytest

from relax.utils.rotate_ckpt import rotate_ckpt


@pytest.mark.parametrize("rotate", [False, True])
def test_rotate_ckpt_ignores_directories_newer_than_successful_save(tmp_path, rotate):
    old, latest, incomplete = [tmp_path / f"iter_{step:07d}" for step in (15, 19, 23)]
    for path in (old, latest, incomplete):
        path.mkdir()

    args = SimpleNamespace(max_actor_ckpt_to_keep=1, rotate_ckpt=rotate, save=str(tmp_path), save_interval=4)
    rotate_ckpt(args, global_step=19)

    assert not old.exists()
    assert latest.is_dir()
    assert incomplete.is_dir()


@pytest.mark.parametrize("rotate", [False, True])
def test_rotate_ckpt_only_counts_checkpoint_directories(tmp_path, rotate):
    old, previous, latest = [tmp_path / f"iter_{step:07d}" for step in (2, 4, 12)]
    backup = tmp_path / "iter_backup_0000006"
    for path in (old, previous, latest, backup):
        path.mkdir()
    marker = tmp_path / "iter_0000008"
    marker.touch()
    alias = tmp_path / "iter_0000010"
    alias.symlink_to(previous, target_is_directory=True)

    args = SimpleNamespace(max_actor_ckpt_to_keep=2, rotate_ckpt=rotate, save=str(tmp_path), save_interval=2)
    rotate_ckpt(args, global_step=12)

    assert not old.exists()
    assert previous.is_dir()
    assert latest.is_dir()
    assert backup.is_dir()
    assert marker.is_file()
    assert alias.is_symlink()


def test_rotate_ckpt_skips_cleanup_on_metadata_error(tmp_path, monkeypatch):
    checkpoints = [tmp_path / f"iter_{step:07d}" for step in (1, 2, 3)]
    for path in checkpoints:
        path.mkdir()

    original_stat = Path.stat

    def stale_stat(path, *args, **kwargs):
        if path == checkpoints[1]:
            raise OSError(errno.ESTALE, "Stale file handle")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stale_stat)
    args = SimpleNamespace(max_actor_ckpt_to_keep=1, rotate_ckpt=False, save=str(tmp_path))
    rotate_ckpt(args, global_step=3)

    assert set(tmp_path.iterdir()) == set(checkpoints)


def test_rotate_ckpt_committed_only_ignores_failed_newer_directory(tmp_path):
    committed = tmp_path / "iter_0000001"
    committed.mkdir()
    (committed / "COMMITTED").write_text("1", encoding="utf-8")
    failed = tmp_path / "iter_0000002"
    failed.mkdir()

    args = SimpleNamespace(max_actor_ckpt_to_keep=1, rotate_ckpt=False, save=str(tmp_path))
    rotate_ckpt(args, global_step=2, save_dir=str(tmp_path), committed_only=True)

    assert committed.is_dir()
    assert failed.is_dir()


def test_rotate_ckpt_committed_only_never_deletes_latest_valid_checkpoint(tmp_path):
    committed = tmp_path / "iter_0000001"
    committed.mkdir()
    (committed / "COMMITTED").write_text("1", encoding="utf-8")

    args = SimpleNamespace(max_actor_ckpt_to_keep=0, rotate_ckpt=False, save=str(tmp_path))
    rotate_ckpt(args, global_step=1, save_dir=str(tmp_path), committed_only=True)

    assert committed.is_dir()
