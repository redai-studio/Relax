# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Resolve the Qwen4 DDP runtime libraries and actor settings."""

from __future__ import annotations

import json
import os
import site
import sys
from pathlib import Path

from scripts.training.sft.qwen38_nvfp4.environment import directory


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def training_environment() -> dict[str, str]:
    """Validate the shared adapter and use explicit paths for the worker."""
    sys.path.insert(0, str(ROOT / "relax/backends/megatron/mok_nvfp4"))
    from native.build import validate

    megatron = directory("MEGATRON")
    adapter = validate(directory("QWEN38_ADAPTER_DIR"))
    cublas = directory("QWEN38_CUBLAS_LIB_DIR")
    preloads = (adapter, cublas / "libcublasLt.so.13", cublas / "libcublas.so.13")
    for library in preloads:
        if not library.is_file():
            raise FileNotFoundError(library)
    run = directory("SAVE_DIR", required=False) / os.environ["EXP_NAME"]
    env = json.loads((HERE / "environment.json").read_text())
    pythonpath = [str(ROOT), str(megatron)]
    if os.environ.get("QWEN38_EXTRA_PYTHONPATH"):
        pythonpath.extend(os.environ["QWEN38_EXTRA_PYTHONPATH"].split(os.pathsep))
    if os.environ.get("TE_SOURCE"):
        te = directory("TE_SOURCE")
        if not (te / "transformer_engine/__init__.py").is_file():
            raise ValueError("TE_SOURCE must contain the patched transformer_engine package")
        env["TE_SOURCE"] = str(te)
        pythonpath.append(str(te))
    if os.environ.get("FLASHINFER_CUBIN_DIR"):
        env["FLASHINFER_CUBIN_DIR"] = os.environ["FLASHINFER_CUBIN_DIR"]

    libraries = []
    for name in ("nvidia/nccl/lib", "torch/lib", "nvidia/nvshmem/lib"):
        found = next((Path(root) / name for root in site.getsitepackages() if (Path(root) / name).is_dir()), None)
        if found:
            libraries.append(str(found))
    libraries.extend(filter(None, os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)))
    env.update(
        RELAX=str(ROOT),
        MEGATRON=str(megatron),
        PYTHONPATH=os.pathsep.join(filter(None, pythonpath)),
        LD_PRELOAD=os.pathsep.join(map(str, preloads)),
        LD_LIBRARY_PATH=os.pathsep.join(dict.fromkeys(libraries)),
        QWEN38_ADAPTER_DIR=str(adapter.parent),
        QWEN38_CUBLAS_LIB_DIR=str(cublas),
        QWEN38_WORKSPACE=str(ROOT),
        MODEL_DIR=str(directory("MODEL_DIR")),
        DATA_DIR=os.environ["DATA_DIR"],
        SAVE_DIR=str(run),
        QWEN38_RUN_DIR=str(run),
        TENSORBOARD_DIR=str(run / "tensorboard"),
        CLEARML_CACHE_DIR=str(run / "clearml"),
        RELAX_PROFILE_DIR=str(run / "traces"),
        RELAX_AUTOTUNE_LOG_DIR=str(run / "autotune"),
        RELAX_PROPAGATE_ENV_VARS=(
            "QWEN38_WORKSPACE,SAVE_DIR,RELAX_PROFILE_DIR,TENSORBOARD_DIR,CLEARML_CACHE_DIR,CLEARML_OFFLINE_MODE,"
            "PYTHONDONTWRITEBYTECODE,LD_LIBRARY_PATH,NVLINK_DOMAIN_SIZE,USE_MNNVL,CUDA_DEVICE_MAX_CONNECTIONS,"
            "QWEN38_RUN_DIR,RELAX_SKIP_NONFINITE_GRAD,LD_PRELOAD,FLASHINFER_CUBIN_DIR,TE_SOURCE,"
            "QWEN38_ADAPTER_DIR,QWEN38_CUBLAS_LIB_DIR"
        ),
    )
    return env


if __name__ == "__main__":
    json.dump(training_environment(), sys.stdout, separators=(",", ":"))
