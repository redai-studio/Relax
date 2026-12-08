# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Print the CUDA driver search path for a process on this node."""

import os
import re
import stat
import sys
from pathlib import Path


def select_library_path(library_path: str, cuda_home: Path, driver_version: Path) -> str:
    """Enable CUDA forward compatibility only on older drivers."""
    compat = cuda_home / "compat"
    libcuda = compat / "libcuda.so.1"
    if not driver_version.is_file():
        return library_path
    try:
        if not stat.S_ISREG(libcuda.stat().st_mode):
            return library_path
    except (FileNotFoundError, NotADirectoryError):
        return library_path

    # Compare driver branches, not toolkit versions or patch levels. CUDA 13.0
    # ships R580 libraries and needs no override on any R580 host.
    image = re.fullmatch(r"libcuda\.so\.(\d+)\.\d+(?:\.\d+)?", libcuda.resolve().name)
    host = re.search(r"\b(\d{3})\.\d+", driver_version.read_text().split("\n", 1)[0])
    if not image or not host:
        return library_path

    resolved = compat.resolve()
    entries = re.split("[:;]", library_path) if library_path else []
    paths = [path for path in entries if not path or Path(path).resolve() != resolved]
    if int(host[1]) < int(image[1]):
        paths.insert(0, str(compat))
    if paths == entries:
        return library_path
    # A single empty entry still means the current directory. glibc ignores an
    # entirely empty LD_LIBRARY_PATH instead of searching that directory.
    if paths == [""]:
        return "."
    return os.pathsep.join(paths)


if __name__ == "__main__":
    sys.stdout.write(
        select_library_path(
            os.environ.get("LD_LIBRARY_PATH", ""),
            Path(os.environ.get("CUDA_HOME") or "/usr/local/cuda"),
            Path("/proc/driver/nvidia/version"),
        )
    )
