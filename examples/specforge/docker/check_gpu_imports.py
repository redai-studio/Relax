# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Run Relax GPU checks and exercise SpecForge training on the target device."""

import os
import runpy
import subprocess
import sys
from pathlib import Path


def main() -> None:
    checks = Path(__file__).resolve().parent
    subprocess.run([sys.executable, checks.parent / "check_gpu_imports.py"], check=True)

    import torch

    arch = os.environ.get("RELAX_GPU_ARCH")
    capability = torch.cuda.get_device_capability()
    supported = {"hopper": {(9, 0)}, "blackwell": {(10, 0), (10, 3)}}
    if arch and capability not in supported[arch]:
        raise RuntimeError(f"{arch} image, found {torch.cuda.get_device_name()} with SM {capability}")

    from sgl_kernel import rmsnorm

    values = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16)
    weight = torch.ones_like(values[0])
    expected = values.float() * torch.rsqrt(values.float().square().mean(dim=-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(rmsnorm(values, weight), expected.to(values.dtype), rtol=0.016, atol=0.001)

    dspark = runpy.run_path(str(checks / "test_dspark_v4.py"))
    dflash2 = runpy.run_path(str(checks / "test_dflash2.py"))
    with torch.device("cuda"):
        dspark["TestDSparkV4Model"]().test_forward_and_backward()
        dflash2["DFlash2ArchitectureTest"]().test_backward_reaches_convolution_parameters()
    subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_runtime/test_dspark_offline_launch.py"],
        cwd=checks,
        check=True,
    )


if __name__ == "__main__":
    main()
