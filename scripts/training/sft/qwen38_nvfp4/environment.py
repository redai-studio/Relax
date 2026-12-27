# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Validate the offline inputs and produce the same explicit environment for
Ray and its train actors."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from importlib import metadata, util
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def check_dependencies(core: Path, te: Path | None, cublas: Path) -> None:
    """Check feature availability in the submit environment, without importing
    CUDA modules."""
    required = {
        "core/distributed/fsdp/src/megatron_fsdp/megatron_fsdp.py": "_unshard_for_compute",
        "core/transformer/moe/megakernel/mok/backend.py": "_relax_routed_forward",
        "core/transformer/attention.py": "_relax_fp8_projection",
        "core/ssm/gated_delta_net/gdn.py": "_relax_fp8_projection",
        "bridge/models/qwen_vl/modelling_qwen3_vl/transformer_block.py": "_relax_checkpoint_wrapper",
    }
    if os.environ.get("Q38_MTP") == "1":
        required["core/recompute.py"] = "_relax_checkpoint_wrapper"
    for filename, feature in required.items():
        if feature not in (core / "megatron" / filename).read_text():
            raise ValueError(f"Missing {feature} in {filename}. Use this checkout's Blackwell Megatron patch.")
    for module in ("libcublasLt.so.13", "libcublas.so.13"):
        if not (cublas / module).is_file():
            raise FileNotFoundError(cublas / module)
    if te is not None:
        if not (te / "transformer_engine/__init__.py").is_file():
            raise ValueError(f"TE_SOURCE should contain the transformer_engine package: {te}")
        sys.path.insert(0, str(te))
    spec = util.find_spec("transformer_engine")
    if not spec or not spec.origin:
        raise ValueError("Install the Relax CUDA 13 build of Transformer Engine 2.18.0")
    pytorch = Path(spec.origin).parent / "pytorch"
    if not (pytorch / "tensor/nvfp4_tensor.py").is_file():
        raise ValueError(f"Missing Transformer Engine NVFP4 support in {pytorch}")
    for filename, feature in (
        ("module/linear.py", "all_gather_gemm"),
        ("cpp_extensions/gemm.py", "sm_margin"),
    ):
        if feature not in (pytorch / filename).read_text():
            raise ValueError(
                f"Missing {feature} in {pytorch / filename}. Use the patched Relax CUDA 13 image or check TE_SOURCE."
            )
    mok = util.find_spec("mok")
    if not mok or not mok.origin or not list(Path(mok.origin).parent.glob("_C*.so")):
        raise ValueError("Install the Blackwell MoK extension or put its package next to transformer_engine")
    for name, supported in (
        ("transformer_engine", ("2.18.0",)),
        ("nvidia-cutlass-dsl", ("4.6.2", "4.8.0")),
        ("nvidia-cudnn-frontend", ("1.30.0",)),
        ("flashinfer-python", ("0.6.18",)),
    ):
        version = metadata.version(name)
        if version not in supported:
            raise ValueError(f"{name} requires {' or '.join(supported)}, found {version}")


def directory(key: str, *, required: bool = True) -> Path:
    path = Path(os.environ[key])
    if not path.is_absolute() or (required and not path.is_dir()):
        raise ValueError(f"Expected an absolute directory in {key}")
    return path.resolve()


def environment() -> dict[str, str]:
    sys.path.insert(0, str(ROOT / "relax/backends/megatron/mok_nvfp4"))
    from native.build import validate

    roots = {kind: directory(kind.upper()) for kind in ("relax", "megatron")}
    te = directory("TE_SOURCE") if os.environ.get("TE_SOURCE") else None
    cublas = directory("QWEN38_CUBLAS_LIB_DIR")
    run = directory("QWEN38_RUN_DIR", required=False)
    if run.exists():
        raise FileExistsError(f"Use a new run directory: {run}")
    if roots["relax"] != ROOT:
        raise ValueError("The training process must import Relax from this checkout")
    check_dependencies(roots["megatron"], te, cublas)
    adapter = validate(directory("QWEN38_ADAPTER_DIR"))
    cache = Path(os.environ.get("QWEN38_LOCAL_CACHE", Path(tempfile.gettempdir()) / "qwen38-128k"))
    if not cache.is_absolute():
        raise ValueError("The node-local cache must be an absolute path")
    env = json.loads((HERE / "environment.json").read_text())
    if os.environ.get("Q38_MTP_MIX_FP8") == "1" and os.environ.get("Q38_MTP") != "1":
        raise ValueError("Q38_MTP_MIX_FP8 requires Q38_MTP=1")
    for option in ("Q38_TE_FP8_CACHE_X", "Q38_MTP_MIX_FP8"):
        if os.environ.get(option) == "1":
            env[option] = "1"
    if "LCE_BWD_VOCAB_SPLIT_SIZE" in os.environ:
        # Blackwell dLogits uses 256-column tiles. This TP2 recipe has 124160 local vocabulary entries.
        split = int(os.environ["LCE_BWD_VOCAB_SPLIT_SIZE"])
        if not 0 < split <= 124160 or split % 256:
            raise ValueError("LCE_BWD_VOCAB_SPLIT_SIZE must be a positive multiple of 256 up to 124160")
        env["LCE_BWD_VOCAB_SPLIT_SIZE"] = str(split)
    env.update(
        {
            key: os.environ[key]
            for key in (
                "MASTER_ADDR",
                "NCCL_SOCKET_IFNAME",
                "GLOO_SOCKET_IFNAME",
                "NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME",
                "LD_LIBRARY_PATH",
                "FLASHINFER_CUBIN_DIR",
            )
            if os.environ.get(key)
        }
    )
    pythonpath = [ROOT, roots["megatron"]]
    if te is not None:
        env["TE_SOURCE"] = str(te)
        pythonpath.append(te)
    env.update(
        RELAX=str(roots["relax"]),
        MEGATRON=str(roots["megatron"]),
        PYTHONPATH=os.pathsep.join(map(str, pythonpath)),
        LD_PRELOAD=":".join(map(str, (adapter, cublas / "libcublasLt.so.13", cublas / "libcublas.so.13"))),
        QWEN38_CUBLAS_LIB_DIR=str(cublas),
        MODEL_DIR=str(directory("MODEL_DIR")),
        DATA_DIR=str(directory("DATA_DIR")),
        SAVE_DIR=str(run),
        QWEN38_RUN_DIR=str(run),
        EXP_NAME=os.environ["EXP_NAME"],
        TENSORBOARD_DIR=str(run / "tensorboard"),
        CLEARML_CACHE_DIR=str(run / "clearml-cache"),
        RELAX_PROFILE_DIR=str(run / "traces"),
        RELAX_AUTOTUNE_LOG_DIR=str(run / "autotune"),
        RELAX_KERNEL_CACHE_LOCAL_DIR=str(cache),
    )
    for key, name in (
        ("HF_HOME", "hf"),
        ("XDG_CACHE_HOME", "xdg"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("TRITON_CACHE_DIR", "triton"),
        ("TILELANG_CACHE_DIR", "tilelang"),
        ("CUDA_CACHE_PATH", "cuda"),
        ("TORCH_EXTENSIONS_DIR", "extensions"),
        ("CUTE_DSL_CACHE_DIR", "cute"),
    ):
        env[key] = str(cache / name)
    env["RELAX_PROPAGATE_ENV_VARS"] = ",".join(sorted(env))
    return env


if __name__ == "__main__":
    sys.stdout.write(json.dumps({"env_vars": environment()}, separators=(",", ":")))
