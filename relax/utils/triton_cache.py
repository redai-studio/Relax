# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any

from relax.utils.env import Envs
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)

_LOCAL_CACHE_ROOT = "/tmp"
_initialized_cache: tuple[int, Path] | None = None


def _read_seed_group(group_path: Path, source: Path, files: set[Path]) -> dict[str, Any]:
    try:
        group = json.loads((source / group_path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid Triton cache group: {source / group_path}") from exc
    child_paths = group.get("child_paths") if isinstance(group, dict) else None
    if not isinstance(child_paths, dict) or not child_paths:
        raise ValueError(f"Invalid Triton cache group: {source / group_path}")

    for name, raw_path in child_paths.items():
        if not isinstance(raw_path, str):
            raise ValueError(f"Invalid member {name!r} in Triton cache group: {source / group_path}")
        child_path = Path(raw_path)
        if not child_path.is_relative_to(source):
            raise ValueError(f"Member {name!r} is outside Triton cache seed: {source / group_path}")
        relative_child = child_path.relative_to(source)
        if relative_child.parent != group_path.parent or relative_child not in files:
            raise ValueError(f"Missing or misplaced member {name!r} in Triton cache group: {source / group_path}")
        child_paths[name] = relative_child
    return group


def initialize_triton_cache_from_seed() -> Path | None:
    """Give this worker a persistent writable copy of the published Triton
    cache."""
    global _initialized_cache

    seed_dir = Envs.RELAX_TRITON_CACHE_SEED_DIR
    if not seed_dir:
        return None
    pid = os.getpid()
    if _initialized_cache is not None and _initialized_cache[0] == pid:
        return _initialized_cache[1]

    source = Path(seed_dir).resolve(strict=True)
    if not source.is_dir():
        raise NotADirectoryError(source)

    files: set[Path] = set()
    for entry in source.rglob("*"):
        mode = entry.lstat().st_mode
        if stat.S_ISREG(mode):
            files.add(entry.relative_to(source))
        elif not stat.S_ISDIR(mode):
            raise ValueError(f"Unsupported entry in Triton cache seed: {entry}")

    if not files:
        raise ValueError(f"Triton cache seed has no files: {source}")
    groups = {
        path: _read_seed_group(path, source, files)
        for path in files
        if path.name.startswith("__grp__") and path.suffix == ".json"
    }

    local = Path(tempfile.mkdtemp(prefix=f"relax-triton-cache-{pid}-", dir=_LOCAL_CACHE_ROOT))
    for path in files:
        target = local / path
        target.parent.mkdir(parents=True, exist_ok=True)
        group = groups.get(path)
        if group is None:
            shutil.copyfile(source / path, target)
        else:
            # Triton's group metadata uses absolute paths to its own artifacts.
            group["child_paths"] = {name: str(local / child) for name, child in group["child_paths"].items()}
            target.write_text(json.dumps(group), encoding="utf-8")

    os.environ["TRITON_CACHE_DIR"] = str(local)
    knobs = getattr(sys.modules.get("triton"), "knobs", None)
    cache_knobs = getattr(knobs, "cache", None)
    if cache_knobs is not None:
        cache_knobs.dir = str(local)

    _initialized_cache = (pid, local)
    logger.info("Initialized Triton cache from %s into %s with %d files", source, local, len(files))
    return local
