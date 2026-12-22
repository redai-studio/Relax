# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Build the FlashInfer AOT sampling kernel for Blackwell."""

import importlib.metadata as md
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def missing_jit_cache_providers() -> list[str]:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    try:
        shim = md.distribution("flashinfer-jit-cache")
    except md.PackageNotFoundError:
        # CUDA 13 base images can opt out of the provider cache.
        return []
    from flashinfer_jit_cache import get_jit_cache_providers

    expected = f"{md.version('flashinfer-python')}+cu130"
    if shim.version != expected:
        raise RuntimeError(f"Expected FlashInfer CUDA 13 shim {expected}, found {shim.version}")
    available = {
        canonicalize_name(provider.distribution): provider.version
        for provider in get_jit_cache_providers()
        if all((provider.jit_cache_dir / name / f"{name}.so").is_file() for name in provider.modules)
    }
    requirements = [Requirement(value) for value in shim.requires or ()]
    return [
        str(req)
        for req in requirements
        if canonicalize_name(req.name).startswith("flashinfer-jit-cache-")
        and (
            canonicalize_name(req.name) not in available or available[canonicalize_name(req.name)] not in req.specifier
        )
    ]


def cubin_targets(path: Path) -> set[str]:
    resources = subprocess.check_output(
        ["/usr/local/cuda/bin/cuobjdump", "--dump-resource-usage", str(path)], text=True
    )
    # ELF headers preserve the family suffix; --list-elf may print sm_100f as sm_100.
    return {
        arch.replace("sm_", "sm")
        for arch in re.findall(r"Fatbin elf code:\s*=+\s*arch = (sm_\d+[af]?)(?=\s|$)", resources)
    }


def main() -> None:
    if os.environ.get("GPU_ARCH") != "blackwell":
        sys.stdout.write(f"skip flashinfer sampling rebuild (GPU_ARCH={os.environ.get('GPU_ARCH')})\n")
        raise SystemExit(0)

    from flashinfer.compilation_context import CompilationContext
    from flashinfer.jit import env as jit_env
    from flashinfer.jit._cuda_architecture import cuda_binary_target_compatibility_score
    from flashinfer.jit.sampling import gen_sampling_module

    spec = gen_sampling_module()
    spec.build(verbose=True)
    built = spec.jit_library_path
    actual = cubin_targets(built)
    targets = {f"sm{major}{minor}" for major, minor in CompilationContext().TARGET_CUDA_ARCHS}
    missing = {t for t in targets if all(cuda_binary_target_compatibility_score(b, t) is None for b in actual)}
    if not targets or missing:
        raise RuntimeError(f"FlashInfer sampling cubins {sorted(actual)} do not cover build targets {sorted(targets)}")

    # FlashInfer 0.7 resolves its package-local AOT path before per-architecture providers.
    destination = jit_env.FLASHINFER_AOT_DIR / "sampling" / "sampling.so"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built, destination)
    resolved = jit_env.get_aot_artifacts("sampling")
    if len(resolved) != 1 or resolved[0].path.resolve() != destination.resolve():
        raise RuntimeError(f"FlashInfer did not select installed sampling kernel: {resolved}")
    sys.stdout.write(f"installed FlashInfer sampling.so -> {destination}\n")


if __name__ == "__main__":
    # The upstream image can copy provider metadata without the kernel packages.
    # Reinstall only incomplete wheels, before FlashInfer caches its providers.
    missing = missing_jit_cache_providers()
    if missing:
        if sys.argv[1:] == ["--providers-reinstalled"]:
            raise SystemExit(f"Incomplete FlashInfer providers: {missing}")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--force-reinstall",
                "--no-deps",
                "--no-cache-dir",
                "--index-url",
                "https://flashinfer.ai/whl/cu130",
                *missing,
            ],
            check=True,
        )
        os.execv(sys.executable, [sys.executable, __file__, "--providers-reinstalled"])
    main()
