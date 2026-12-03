# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Select the CUDA driver search path before starting a node or Ray worker."""

import os
import re
import sys
from pathlib import Path


def select_library_path(library_path: str, cuda_home: Path, driver_version: Path) -> str:
    """Enable CUDA forward compatibility only on older drivers."""
    compat = cuda_home / "compat"
    libcuda = compat / "libcuda.so.1"
    if not libcuda.is_file() or not driver_version.is_file():
        return library_path

    # Compare driver branches, not toolkit versions or patch levels. CUDA 13.0
    # ships R580 libraries and needs no override on any R580 host.
    image = re.fullmatch(r"libcuda\.so\.(\d+)\.\d+(?:\.\d+)?", libcuda.resolve().name)
    host = re.search(r"\b(\d{3})\.\d+", driver_version.read_text().split("\n", 1)[0])
    if not image or not host:
        return library_path

    resolved = compat.resolve()
    paths = [path for path in library_path.split(os.pathsep) if path and Path(path).resolve() != resolved]
    if int(host[1]) < int(image[1]):
        paths.insert(0, str(compat))
    return os.pathsep.join(paths)


if __name__ == "__main__":
    selected = select_library_path(
        os.environ.get("LD_LIBRARY_PATH", ""),
        Path(os.environ.get("CUDA_HOME") or "/usr/local/cuda"),
        Path("/proc/driver/nvidia/version"),
    )
    if len(sys.argv) == 1:
        sys.stdout.write(selected)
    else:
        # External clusters already have running raylets. Apply the local path
        # at exec time, before the dynamic loader initializes the Python worker.
        os.environ["LD_LIBRARY_PATH"] = selected
        os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
