# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Keep or rebuild the bundled SGLang kernel with SM103 support."""

import importlib.metadata as md
import os
import re
import subprocess
import sys
from pathlib import Path


try:
    import tomllib
except ModuleNotFoundError:
    # Python 3.10 CI already receives this backport through pytest.
    import tomli as tomllib


SGLANG_SOURCE = Path("/sgl-workspace/sglang")


def common_ops() -> list[Path]:
    dist = md.distribution("sglang-kernel")
    libs = [
        Path(dist.locate_file(f))
        for f in dist.files or []
        if Path(str(f)).name.startswith("common_ops") and str(f).endswith(".so")
    ]
    # SGLang selects the precise-math sm100 variant for Blackwell. A compatible
    # cubin in the Hopper variant alone does not validate the library Blackwell loads.
    blackwell = [lib for lib in libs if lib.parent.name == "sm100"]
    libs = blackwell or [lib for lib in libs if lib.parent.name == "sgl_kernel"]
    if not libs:
        raise RuntimeError("sglang-kernel Blackwell common_ops library missing")
    return libs


def has_blackwell_cubins(libs: list[Path]) -> bool:
    # --list-elf can label sm_100f as sm_100. Read ELF headers and exclude PTX.
    for lib in libs:
        output = subprocess.check_output(
            ["/usr/local/cuda/bin/cuobjdump", "--dump-resource-usage", str(lib)], text=True
        )
        arches = set(re.findall(r"Fatbin elf code:\s*=+\s*arch = sm_(\w+)(?=\s|$)", output))
        if "100f" in arches:
            continue
        if not (arches & {"100", "100a"} and arches & {"103", "103a", "103f"}):
            return False
    return bool(libs)


def check_cu129_blackwell() -> None:
    # External train images bypass the builder. Check the selected runtime binaries too.
    kernel = md.distribution("sglang-kernel")
    ep = md.distribution("sgl-deep-ep")
    groups = {
        "SGLang common_ops": common_ops(),
        "SGLang FlashMLA": [kernel.locate_file(f) for f in kernel.files or () if f.match("*/flashmla_ops*.so")],
        "DeepEP": [ep.locate_file(f) for f in ep.files or () if f.suffix == ".so"],
    }
    for name, libs in groups.items():
        if not has_blackwell_cubins(libs):
            raise RuntimeError(f"{name} lacks SM100/SM103 cubins in the CUDA 12.9 Blackwell image")


def kernel_source(root: Path, version: str) -> Path:
    # v0.5.20 moved AOT kernels into the Python source tree.
    candidates = (root / "python/sglang/kernels/aot", root / "sgl-kernel")
    for source in candidates:
        if not (source / "CMakeLists.txt").is_file() or not (source / "pyproject.toml").is_file():
            continue
        project = tomllib.loads((source / "pyproject.toml").read_text())["project"]
        if project.get("name") != "sglang-kernel" or project.get("version") != version:
            raise RuntimeError(f"Kernel source {source} does not match installed sglang-kernel=={version}")
        return source
    raise FileNotFoundError(f"SGLang kernel build sources missing; checked: {', '.join(map(str, candidates))}")


def require_sm103_target(cmake: Path) -> None:
    if '"-gencode=arch=compute_103a,code=sm_103a"' not in cmake.read_text():
        raise RuntimeError("SGLang patch is missing the SM103 build target")


def main() -> None:
    if os.environ["GPU_ARCH"] != "blackwell":
        return

    # Pin the installed distribution before downstream dependency resolution.
    with Path(os.environ["PIP_CONSTRAINT"]).open("a") as constraints:
        constraints.write(f"sglang-kernel=={md.version('sglang-kernel')}\n")

    if has_blackwell_cubins(common_ops()):
        sys.stdout.write("sglang-kernel carries cubins for SM100 and SM103; keeping base build\n")
    else:
        before = md.version("sglang-kernel")
        source = kernel_source(SGLANG_SOURCE, before)
        require_sm103_target(source / "CMakeLists.txt")
        env = dict(
            os.environ,
            CUDA_HOME="/usr/local/cuda",
            MAX_JOBS="32",
            CMAKE_BUILD_PARALLEL_LEVEL="32",
            CMAKE_POLICY_VERSION_MINIMUM="3.5",
        )
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-cache-dir", "scikit-build-core", "cmake", "ninja"],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                ".",
                "--no-build-isolation",
                "--force-reinstall",
                "--no-deps",
                "--no-cache-dir",
            ],
            cwd=source,
            env=env,
            check=True,
        )
        assert md.version("sglang-kernel") == before, "Unexpected sgl-kernel version change"
        assert has_blackwell_cubins(common_ops()), "Rebuilt sgl-kernel lacks SM100/SM103 coverage"


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-cu129-blackwell"]:
        check_cu129_blackwell()
    else:
        main()
