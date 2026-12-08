# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from relax.utils import triton_cache


@pytest.fixture
def cache_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    seed = tmp_path.resolve() / "seed"
    entry_dir = seed / "hash"
    entry_dir.mkdir(parents=True)
    artifact = entry_dir / "kernel.cubin"
    artifact.write_bytes(b"binary")
    artifact.chmod(0o444)
    group = {"child_paths": {artifact.name: str(artifact)}, "other_metadata": 1}
    (entry_dir / "__grp__kernel.json").write_text(json.dumps(group), encoding="utf-8")
    (entry_dir / "autotuning.json").write_bytes(b'{"config": 1}')
    monkeypatch.setenv("RELAX_TRITON_CACHE_SEED_DIR", str(seed))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(seed))
    monkeypatch.setattr(triton_cache, "_LOCAL_CACHE_ROOT", str(tmp_path))
    monkeypatch.setattr(triton_cache, "_initialized_cache", None)
    return seed


def test_triton_cache_seed_unset_is_noop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RELAX_TRITON_CACHE_SEED_DIR", raising=False)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    cache_knobs = SimpleNamespace(dir=str(tmp_path))
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(knobs=SimpleNamespace(cache=cache_knobs)))

    assert triton_cache.initialize_triton_cache_from_seed() is None
    assert os.environ["TRITON_CACHE_DIR"] == cache_knobs.dir == str(tmp_path)
    assert not list(tmp_path.iterdir())


def test_triton_cache_seed_copies_and_rebases_metadata(cache_seed: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_knobs = SimpleNamespace(dir=str(cache_seed))
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(knobs=SimpleNamespace(cache=cache_knobs)))
    relative_group_path = Path("hash/__grp__kernel.json")
    original = (cache_seed / relative_group_path).read_bytes()

    local = triton_cache.initialize_triton_cache_from_seed()

    assert local is not None
    assert os.environ["TRITON_CACHE_DIR"] == cache_knobs.dir == str(local)
    assert local != cache_seed
    assert (local / "hash/autotuning.json").read_bytes() == (cache_seed / "hash/autotuning.json").read_bytes()
    local_artifact = local / "hash/kernel.cubin"
    assert json.loads((local / relative_group_path).read_text(encoding="utf-8")) == {
        "child_paths": {"kernel.cubin": str(local_artifact)},
        "other_metadata": 1,
    }
    assert local_artifact.read_bytes() == b"binary"
    local_artifact.write_bytes(b"local change")
    assert triton_cache.initialize_triton_cache_from_seed() == local
    assert local_artifact.read_bytes() == b"local change"
    assert (cache_seed / "hash/kernel.cubin").read_bytes() == b"binary"
    assert (cache_seed / relative_group_path).read_bytes() == original

    another_pid = os.getpid() + 1
    monkeypatch.setattr(triton_cache.os, "getpid", lambda: another_pid)
    other_local = triton_cache.initialize_triton_cache_from_seed()
    assert other_local is not None and other_local != local
    assert (other_local / "hash/kernel.cubin").read_bytes() == b"binary"
    assert os.environ["TRITON_CACHE_DIR"] == cache_knobs.dir == str(other_local)


@pytest.mark.parametrize(
    ("child_path", "error"),
    [
        ("hash/missing.cubin", "Missing or misplaced member"),
        ("hash/../hash/kernel.cubin", "Missing or misplaced member"),
        ("other/kernel.cubin", "Missing or misplaced member"),
        ("../hash/kernel.cubin", "Missing or misplaced member"),
    ],
)
def test_triton_cache_seed_rejects_bad_group_member(cache_seed: Path, child_path: str, error: str) -> None:
    raw_path = cache_seed / child_path
    if child_path == "other/kernel.cubin":
        raw_path.parent.mkdir()
        raw_path.write_bytes(b"misplaced")
    group = {"child_paths": {"kernel.cubin": str(raw_path)}}
    (cache_seed / "hash/__grp__kernel.json").write_text(json.dumps(group), encoding="utf-8")

    with pytest.raises(ValueError, match=error):
        triton_cache.initialize_triton_cache_from_seed()
    assert os.environ["TRITON_CACHE_DIR"] == str(cache_seed)
    assert not list(cache_seed.parent.glob("relax-triton-cache-*"))


def test_triton_cache_seed_rejects_symlink(cache_seed: Path) -> None:
    (cache_seed / "hash/link.cubin").symlink_to(cache_seed / "hash/kernel.cubin")

    with pytest.raises(ValueError, match="Unsupported entry"):
        triton_cache.initialize_triton_cache_from_seed()


def test_triton_cache_seed_rejects_external_group_member(cache_seed: Path) -> None:
    external = cache_seed.parent / "seed-other/hash/kernel.cubin"
    external.parent.mkdir(parents=True)
    external.write_bytes(b"external")
    group = {"child_paths": {"kernel.cubin": str(external)}}
    (cache_seed / "hash/__grp__kernel.json").write_text(json.dumps(group), encoding="utf-8")

    with pytest.raises(ValueError, match="outside Triton cache seed"):
        triton_cache.initialize_triton_cache_from_seed()
