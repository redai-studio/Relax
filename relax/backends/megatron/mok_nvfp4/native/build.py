# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Build just the SM103 dual-layout TE adapter.

Never modify CUDA or the installed TE package.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sysconfig
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCES = ("output.cpp", "launch.cuh", "grouped_cast.cu")
LIBRARY = "libq38_te_column_output.so"


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(folder: Path) -> Path:
    library = folder / LIBRARY
    expected = json.loads((folder / "build.json").read_text())
    if expected["files"] != {p.name: digest(p) for p in [library, *(HERE / s for s in SOURCES)]}:
        raise ValueError("Rebuild the TE adapter in a new directory. Binary or source checksum mismatch.")
    return library


def build(te_source: Path, cutlass: Path, cuda: Path, site: Path, destination: Path) -> None:
    te = te_source / "transformer_engine"
    headers = {
        te
        / "common/include/transformer_engine/hadamard_transform.h": "5af367ccca0c9eff48fcd3eb1984b1f45c2b7802213924ef64ae78bca40d74f7",
        cutlass / "include/cutlass/cutlass.h": "b0983633d014d2d7955d6e4963fe3338e8f444ad3ae4ff7096041f4d87fcf82e",
    }
    for header, sha in headers.items():
        if digest(header) != sha:
            raise ValueError(f"Expected TE 2.18 and its matching CUTLASS submodule, check {header}")
    includes = [
        te,
        te / "common/include",
        cutlass / "include",
        cutlass / "tools/util/include",
        te / "common/hadamard_transform",
        cuda / "include",
        cuda / "include/cccl",
        site / "nvidia/cu13/include",
        site / "nvidia/cudnn/include",
        site / "nvidia/nccl/include",
    ]
    inc = [f"-I{path}" for path in includes]
    te_lib = site / "transformer_engine/wheel_lib"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("LD_PRELOAD", None)
    compiler = env.get("CXX", "g++")
    if destination.exists():
        raise FileExistsError(f"Build into a new directory, not {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp) / "package"
        folder.mkdir()
        lib = folder / LIBRARY
        obj = Path(tmp) / "cast.o"
        subprocess.run(
            [
                cuda / "bin/nvcc",
                "-std=c++17",
                "-O3",
                "-gencode=arch=compute_103a,code=sm_103a",
                "--threads",
                "2",
                "-Xcompiler=-fPIC",
                "-lineinfo",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "-DNDEBUG",
                "-DNVTE_BUILD_NUM_PHILOX_ROUNDS=10",
                *inc,
                "-c",
                HERE / "grouped_cast.cu",
                "-o",
                obj,
            ],
            env=env,
            check=True,
        )
        subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-O2",
                "-fPIC",
                "-shared",
                *inc,
                HERE / "output.cpp",
                obj,
                f"-L{te_lib}",
                "-ltransformer_engine",
                f"-Wl,-rpath,{te_lib}",
                f"-L{cuda / 'lib64'}",
                "-lcudart",
                f"-L{cuda / 'lib64/stubs'}",
                "-lcuda",
                "-ldl",
                "-Wl,--no-undefined",
                "-o",
                lib,
            ],
            env=env,
            check=True,
        )
        files = {p.name: digest(p) for p in [lib, *(HERE / s for s in SOURCES)]}
        (folder / "build.json").write_text(json.dumps({"arch": "sm_103a", "files": files}, indent=2) + "\n")
        validate(folder)
        folder.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--te-source", type=Path, required=True, help="TE v2.18.0 source checkout")
    parser.add_argument("--cutlass", type=Path, required=True, help="TE's CUTLASS submodule")
    parser.add_argument("--output", type=Path, required=True, help="New shared artifact directory")
    parser.add_argument("--site", type=Path, default=Path(sysconfig.get_path("purelib")))
    parser.add_argument("--cuda", type=Path, default=os.environ.get("CUDA_HOME"))
    args = parser.parse_args()
    nvcc = shutil.which("nvcc")
    if args.cuda is None and nvcc is None:
        parser.error("Set --cuda or CUDA_HOME to the installed CUDA 13.0 toolkit")
    toolkit = args.cuda or Path(nvcc).resolve().parents[1]
    build(
        args.te_source.resolve(), args.cutlass.resolve(), toolkit.resolve(), args.site.resolve(), args.output.resolve()
    )
