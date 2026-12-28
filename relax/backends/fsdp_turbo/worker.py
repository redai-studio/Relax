# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Select the training operator libraries before Ray imports the accelerator backend."""

import os
import shlex
import sys
from pathlib import Path
from typing import Any


def train_worker_runtime_env(source: str, env_vars: dict[str, str]) -> dict[str, Any]:
    """Apply worker-local setup only when the training recipe selects CANN mHC."""
    from .turbo_config_utils import read_turbo_payload

    runtime: dict[str, Any] = {"env_vars": env_vars}
    ops = read_turbo_payload(source).get("ops") or {}
    if ops.get("mhc_pre_sinkhorn_premix") == "ascendc":
        # Ray registers worker_process_setup_hook on jobs, not individual actors.
        runtime["py_executable"] = shlex.join([sys.executable, "-m", __name__])
    return runtime


def main() -> None:
    # HyperMulticore registers an incompatible MhcPreSinkhorn tiler under the same operator name.
    vendors = os.environ.get("ASCEND_CUSTOM_OPP_PATH")
    if vendors:
        os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join(
            path for path in vendors.split(os.pathsep) if path and Path(path).name != "hyper_multicore_nn"
        )
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])


if __name__ == "__main__":
    main()
