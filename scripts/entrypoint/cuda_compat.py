# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Select the CUDA driver search path for a process on this node."""

import argparse
import json
import os
import re
import shlex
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


def worker_python() -> str:
    # Ray activates the worker's environment, but the job can supply its own PATH.
    for name in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        if prefix := os.environ.get(name):
            python = Path(prefix) / "bin" / "python"
            if python.is_file() and os.access(python, os.X_OK):
                return str(python)
    return sys.executable


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ray-runtime-env", action="store_true", help="Update Ray runtime env JSON from stdin.")
    mode.add_argument("--exec", dest="worker_args", nargs=argparse.REMAINDER, help="Forward all arguments to Python.")
    args = parser.parse_args()

    if args.ray_runtime_env:
        runtime_env = json.load(sys.stdin)
        # Send the selector with the job so even new workers can start without
        # a shared checkout. Ray activates the worker's Python environment first.
        launcher = shlex.join(["python3", "-c", Path(__file__).read_text(encoding="utf-8"), "--exec"])
        runtime_env.setdefault("py_executable", launcher)
        json.dump(runtime_env, sys.stdout)
        return

    library_path = select_library_path(
        os.environ.get("LD_LIBRARY_PATH", ""),
        Path(os.environ.get("CUDA_HOME") or "/usr/local/cuda"),
        Path("/proc/driver/nvidia/version"),
    )
    if args.worker_args is not None:
        os.environ["LD_LIBRARY_PATH"] = library_path
        python = worker_python()
        os.execv(python, [python, *args.worker_args])
    sys.stdout.write(library_path)


if __name__ == "__main__":
    main()
