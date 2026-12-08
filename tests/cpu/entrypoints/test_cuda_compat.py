# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""CUDA driver selection with versioned library symlinks."""

import json
import os
import shutil
import subprocess
import sys
import venv
from errno import ELOOP
from pathlib import Path

import pytest

from scripts.entrypoint import cuda_compat
from scripts.entrypoint.cuda_compat import select_library_path


@pytest.mark.parametrize(
    "host, image, use_compat",
    [
        ("550.163.01", "575.57.08", True),
        ("570.195.03", "580.126.20", True),
        ("580.178.04", "575.57.08", False),
        ("580.105.08", "580.126.20", False),
    ],
)
def test_driver_selection(tmp_path: Path, host: str, image: str, use_compat: bool) -> None:
    cuda = tmp_path / "cuda"
    toolkit = tmp_path / "toolkit"
    (toolkit / "compat").mkdir(parents=True)
    cuda.symlink_to(toolkit)
    compat = cuda / "compat"
    driver = compat / f"libcuda.so.{image}"
    driver.touch()
    (compat / "libcuda.so.1").symlink_to(driver.name)
    version = tmp_path / "version"
    version.write_text(f"NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  {host}  Release Build\n")
    expected = f"{compat}:torch:nvshmem" if use_compat else "torch:nvshmem"
    for inherited in ("torch:nvshmem", f"{compat}:torch:{compat.resolve()}:nvshmem"):
        assert select_library_path(inherited, cuda, version) == expected

    inherited_with_empty_entry = f"{compat};torch::nvshmem"
    expected_with_empty_entry = inherited_with_empty_entry if use_compat else "torch::nvshmem"
    assert select_library_path(inherited_with_empty_entry, cuda, version) == expected_with_empty_entry

    expected_with_current_directory = f"{compat}:" if use_compat else "."
    for inherited in (f"{compat}:", f";{compat}"):
        assert select_library_path(inherited, cuda, version) == expected_with_current_directory
    assert select_library_path(str(compat), cuda, version) == (str(compat) if use_compat else "")


def test_missing_driver_metadata_preserves_existing_path(tmp_path: Path) -> None:
    compat = tmp_path / "compat"
    compat.mkdir()
    (compat / "libcuda.so.1").touch()
    inherited = f"torch:{compat}"
    assert select_library_path(inherited, tmp_path, tmp_path / "version") == inherited


def test_unresolvable_compat_symlink_reports_link_error(tmp_path: Path) -> None:
    compat = tmp_path / "compat"
    compat.mkdir()
    libcuda = compat / "libcuda.so.1"
    version = tmp_path / "version"
    version.write_text("NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  550.163.01\n")

    libcuda.symlink_to("missing")
    assert select_library_path("torch", tmp_path, version) == "torch"
    libcuda.unlink()
    libcuda.symlink_to(libcuda.name)
    with pytest.raises(OSError) as exc_info:
        select_library_path("torch", tmp_path, version)

    assert exc_info.value.errno == ELOOP
    assert exc_info.value.filename == str(libcuda)


@pytest.mark.parametrize("activated", [True, False])
def test_ray_worker_launcher_executes_python_without_a_checkout(tmp_path: Path, activated: bool) -> None:
    runtime_env = subprocess.run(
        [sys.executable, cuda_compat.__file__, "--ray-runtime-env"],
        input="{}",
        capture_output=True,
        check=True,
        text=True,
        timeout=10,
    )
    launcher = json.loads(runtime_env.stdout)["py_executable"]
    worker_env = tmp_path / "worker-env"
    venv.create(worker_env, with_pip=False)
    env = os.environ.copy()
    if activated:
        env["PATH"] = str(Path(sys.executable).parent)
        env["VIRTUAL_ENV"] = str(worker_env)
    else:
        env.pop("VIRTUAL_ENV", None)
        env.pop("CONDA_PREFIX", None)
        (worker_env / "bin" / "python3").unlink(missing_ok=True)
        env["PATH"] = str(worker_env / "bin")
    env["CUDA_HOME"] = str(tmp_path)
    env["LD_LIBRARY_PATH"] = f"{tmp_path}/torch:{tmp_path}/nvshmem"
    result = subprocess.run(
        [
            shutil.which("bash"),
            "-c",
            f'exec {launcher} "$@"',
            "ray-worker",
            "-c",
            'import json, os, sys; print(json.dumps([sys.prefix, os.environ["LD_LIBRARY_PATH"], sys.argv[1:]]))',
            "--worker-id=42",
            "argument with spaces",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        check=True,
        text=True,
        timeout=10,
    )
    prefix, library_path, args = json.loads(result.stdout)
    assert Path(prefix).resolve() == worker_env.resolve()
    assert library_path == env["LD_LIBRARY_PATH"]
    assert args == ["--worker-id=42", "argument with spaces"]
