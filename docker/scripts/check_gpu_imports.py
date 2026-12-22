# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Check GPU imports inside the built image on a host with a GPU driver."""

import argparse
import itertools
import os
import runpy
import subprocess
import sys
from importlib import import_module
from importlib import metadata as md
from pathlib import Path


def check_deepep_coexistence() -> None:
    # Fresh interpreters exercise both registration orders, not just cached modules.
    code = """
import importlib, sys, torch
assert torch.cuda.is_available()
for name in sys.argv[1:]:
    importlib.import_module(name)
modules = ['deep_ep._C', '_relax_hybrid_ep.deep_ep_cpp', '_relax_deep_ep_v2._C']
events = [importlib.import_module(name).EventHandle for name in modules]
assert len(set(events)) == 3
for event, module in zip(events, modules):
    assert event.__module__ == module
    event().current_stream_wait()
torch.cuda.synchronize()
"""
    for order in itertools.permutations(("deep_ep", "_relax_hybrid_ep", "_relax_deep_ep_v2")):
        subprocess.run([sys.executable, "-c", code, *order], check=True, timeout=180)


def check_specforge() -> None:
    import torch

    arch = os.environ["RELAX_GPU_ARCH"]
    capability = torch.cuda.get_device_capability()
    supported = {"hopper": {(9, 0)}, "blackwell": {(10, 0), (10, 3)}}
    if capability not in supported[arch]:
        raise RuntimeError(f"{arch} image, found {torch.cuda.get_device_name()} with SM {capability}")

    from sgl_kernel import rmsnorm

    values = torch.randn(8, 128, device="cuda", dtype=torch.bfloat16)
    weight = torch.ones_like(values[0])
    expected = values.float() * torch.rsqrt(values.float().square().mean(dim=-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(rmsnorm(values, weight), expected.to(values.dtype), rtol=0.016, atol=0.001)

    checks = Path(__file__).resolve().parent / "specforge-checks"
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


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specforge", action="store_true", help="Also run SpecForge GPU training checks")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "GPU/driver unavailable"
    import_module("transformer_engine.pytorch")
    if torch.version.cuda.startswith("13."):
        import transformer_engine_torch as tex

        version = tex.get_cublasLt_version()
        assert version == 130403, f"Unexpected cuBLASLt version: {version}"
        root = Path(md.distribution("nvidia-cublas").locate_file("nvidia/cu13/lib"))
        expected = {(root / name).resolve() for name in ("libcublas.so.13", "libcublasLt.so.13")}
        mapped = {
            Path(line.split()[-1]).resolve()
            for line in Path("/proc/self/maps").read_text().splitlines()
            if "/libcublas" in line
        }
        assert mapped == expected, f"Expected cuBLAS libraries {expected}, got {mapped}"
    import_module("sgl_kernel")
    expected_sglang = os.environ.get("RELAX_SGLANG_VERSION")
    if expected_sglang:
        sglang = import_module("sglang")
        assert md.version("sglang") == sglang.__version__ == expected_sglang
        import_module("sglang.srt.server_args")
        if expected_sglang == "1.0.0":
            from flash_mla import flash_mla_sparse_fwd
            from sglang.kernels.ops.attention.flash_mla_interface import flash_mla

            assert callable(flash_mla_sparse_fwd)
            assert flash_mla.__name__ == "relax_sgl_flash_mla" and flash_mla.has_legacy()
    if os.environ.get("RELAX_GPU_ARCH") in {"blackwell", "hopper"} or os.environ.get("RELAX_HYBRID_EP_COMMIT"):
        deep_ep = import_module("_relax_hybrid_ep")
        import_module("_relax_hybrid_ep.deep_ep_cpp")
        import_module("_relax_hybrid_ep.hybrid_ep_cpp")
        assert hasattr(deep_ep, "Buffer") and hasattr(deep_ep, "HybridEPBuffer")
    if os.environ.get("RELAX_GPU_ARCH") == "blackwell":
        from transformer_engine.pytorch.cross_entropy import parallel_cross_entropy

        assert callable(parallel_cross_entropy)
        if Path("/etc/relax-qwen35-runtime.json").is_file():
            check_deepep_coexistence()
            optimized_ep = import_module("_relax_deep_ep_v2")
            assert hasattr(optimized_ep, "ElasticBuffer")
            fa4 = import_module("_relax_fa4_pr2968.cute.interface")
            assert callable(fa4.flash_attn_varlen_func)
            flashqla = import_module("flash_qla")
            assert callable(flashqla.chunk_gated_delta_rule)
            expected_nccl = Path(
                md.distribution("nvidia-nccl-cu13").locate_file("nvidia/nccl/lib/libnccl.so.2")
            ).resolve()
            mapped_nccl = {
                Path(line.split()[-1]).resolve()
                for line in Path("/proc/self/maps").read_text().splitlines()
                if "libnccl.so" in line
            }
            assert mapped_nccl == {expected_nccl}, f"Unexpected NCCL libraries: {mapped_nccl}"
    if args.specforge:
        check_specforge()
    sys.stdout.write(f"GPU imports OK: {torch.cuda.get_device_name()} {torch.cuda.get_device_capability()}\n")


if __name__ == "__main__":
    main()
