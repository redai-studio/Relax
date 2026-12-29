# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Resolve Turbo SFT batch settings and Ray worker overrides for 910C."""

import argparse
import json
import os
import sys
import sysconfig
from pathlib import Path

import yaml


def batch_settings(path: str) -> tuple[int, int]:
    with open(path, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    cp = config.get("distributed", {}).get("kv_allgather_parallel_size", 1)
    mbs = config.get("data", {}).get("batch_size", 1)
    if any(type(x) is not int or x <= 0 for x in (cp, mbs)):
        sys.exit("kv_allgather_parallel_size and batch_size must be positive integers")
    return cp, mbs


def check_paths(argv: list[str]) -> None:
    # Check final CLI overrides. SFT writes its cursor before the first model save.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for key in ("--hf-checkpoint", "--prompt-data", "--save", "--load"):
        parser.add_argument(key, type=Path)
    args, _ = parser.parse_known_args(argv)
    if not (args.hf_checkpoint / "model.safetensors.index.json").is_file():
        sys.exit(f"Missing checkpoint index in {args.hf_checkpoint}")
    # Only preflight individual files. The SFT reader resolves directories, lists and row slices.
    data = args.prompt_data
    if data.suffix in (".jsonl", ".parquet", ".yaml", ".yml") and not data.is_dir():
        if not data.is_file() or not data.stat().st_size:
            sys.exit(f"Missing training data: {data}")
    if args.save and args.save.exists() and any(args.save.iterdir()):
        if not args.load or args.load.resolve() != args.save.resolve():
            sys.exit(f"Refusing to reuse non-empty checkpoint directory {args.save}. Choose a new EXP_NAME or resume.")


def runtime_env() -> dict:
    runtime = json.loads(os.getenv("RUNTIME_ENV_JSON") or "{}")
    worker = runtime.setdefault("env_vars", {})
    root = Path(os.environ["FSDP_TURBO_ROOT"]).resolve()
    if not (root / "fsdp_turbo/__init__.py").is_file():
        sys.exit(f"Missing FSDPTurbo in {root}")

    # Discard only generic launcher defaults. Explicit job settings win over the submit shell.
    defaults = dict(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")
    defaults["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"
    if os.getenv("RELAX_ENTRYPOINT_MODE") == "ray-job" and os.getenv("RELAX_REAL_RAY"):
        for key in (*defaults, "LD_LIBRARY_PATH"):
            worker.pop(key, None)
    base_path = worker.get("PYTHONPATH", os.getenv("PYTHONPATH", ""))
    overrides = json.loads(os.getenv("_SFT_RUNTIME_ENV") or "{}")
    custom = overrides.pop("env_vars", {})
    runtime.update(overrides)
    worker.update(custom)

    nic = worker.setdefault("GLOO_SOCKET_IFNAME", os.environ["GLOO_SOCKET_IFNAME"])
    defaults.update(HCCL_SOCKET_IFNAME=nic, TP_SOCKET_IFNAME=nic, HCCL_NPU_SOCKET_PORT_RANGE="auto")
    defaults.update(HCCL_CONNECT_TIMEOUT="900", HCCL_EXEC_TIMEOUT="900", HCCL_BUFFSIZE=None)
    for key, default in defaults.items():
        if value := os.getenv(key) or default:
            worker.setdefault(key, value)
    worker.setdefault("SGL_KERNEL_NPU_SKIP_STANDARD_OPP", "1")
    worker.update(RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES="1", RAY_OVERRIDE_JOB_RUNTIME_ENV="1")
    worker["FSDP_TURBO_ROOT"] = str(root)
    paths = [str(root), os.environ["RELAX"], os.getenv("MEGATRON_BRIDGE_SRC", "/root/Megatron-Bridge/src")]
    paths.extend([os.getenv("MINDSPEED", "/root/MindSpeed"), os.getenv("MEGATRON", "/root/Megatron-LM")])
    paths.extend([custom.get("PYTHONPATH", ""), base_path])
    worker["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(p for part in paths for p in part.split(os.pathsep) if p))
    # Leave worker-local CANN paths intact unless the caller supplied a library path.
    if lib := worker.pop("LD_LIBRARY_PATH", os.getenv("LD_LIBRARY_PATH")):
        torch_lib = os.path.join(sysconfig.get_path("platlib"), "torch", "lib")
        worker["LD_LIBRARY_PATH"] = os.pathsep.join(dict.fromkeys(filter(None, [*lib.split(os.pathsep), torch_lib])))

    # A reused Serve controller needs an explicit list of job overrides.
    forwarded = worker.get("RELAX_PROPAGATE_ENV_VARS", "").split(",")
    forwarded.extend(("GLOO_SOCKET_IFNAME", "FSDP_TURBO_ROOT", "SGL_KERNEL_NPU_SKIP_STANDARD_OPP"))
    forwarded.extend(key for key in (*defaults, "LD_LIBRARY_PATH", "ASCEND_CUSTOM_OPP_PATH") if key in worker)
    worker["RELAX_PROPAGATE_ENV_VARS"] = ",".join(dict.fromkeys(filter(None, forwarded)))
    return runtime


if __name__ == "__main__":
    if sys.argv[1] == "batch":
        print(*batch_settings(sys.argv[2]))
    elif sys.argv[1] == "runtime":
        check_paths(sys.argv[2:])
        print(json.dumps(runtime_env()))
    else:
        sys.exit("Expected batch or runtime")
