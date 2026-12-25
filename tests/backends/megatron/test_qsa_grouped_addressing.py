# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Execute compiled grouped QSA Triton kernels across signed-int32 element offsets on CUDA."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is required for compiled grouped QSA Triton kernels",
)

_GIB = 1024**3
_SCALE = 0.0625
_FREE_MEMORY_WAIT_S = 30.0
_FREE_MEMORY_POLL_S = 0.5


@dataclass(frozen=True)
class _CaseSpec:
    tokens: int
    token: int
    hq: int
    hk: int
    head_dim: int
    width: int
    block_k: int
    num_warps: int
    num_stages: int
    k_rows: int
    selected: int
    required_gib: int


# Each case crosses the signed-int32 element offset limit (2**31 - 1) on a distinct
# pointer expression in grouped._forward and grouped._backward while keeping per-case
# GPU allocations <= 24 GiB so it runs comfortably on H20 under xdist concurrency:
# - query:  token * hq * 256    = (2**19 + 1) * 16 * 256 = 2**31 + 4096 (Q/O/DO/DQ)
# - kv:     selected * hk * 256 = (2**23 + 1) * 1 * 256  = 2**31 + 256  (K/V/DK/DV;
#           matches query's constexpr signature to reuse compiled Triton kernels)
# - routes: token * width       = (2**20 + 1) * 2048     = 2**31 + 2048 (I routes;
#           independent of D, so D=16, BK=64 avoids wasted D=256 dummy-token matmuls)
_CASES: dict[str, _CaseSpec] = {
    "query": _CaseSpec(
        tokens=2**19 + 2,
        token=2**19 + 1,
        hq=16,
        hk=1,
        head_dim=256,
        width=2,
        block_k=16,
        num_warps=4,
        num_stages=3,
        k_rows=2,
        selected=0,
        required_gib=28,
    ),
    "kv": _CaseSpec(
        tokens=1,
        token=0,
        hq=16,
        hk=1,
        head_dim=256,
        width=2,
        block_k=16,
        num_warps=4,
        num_stages=3,
        k_rows=2**23 + 3,
        selected=2**23 + 1,
        required_gib=28,
    ),
    "routes": _CaseSpec(
        tokens=2**20 + 2,
        token=2**20 + 1,
        hq=1,
        hk=1,
        head_dim=16,
        width=2048,
        block_k=64,
        num_warps=4,
        num_stages=3,
        k_rows=2,
        selected=0,
        required_gib=12,
    ),
}


def test_grouped_qsa_large_offsets_match_attention_and_gradients() -> None:
    pytest.importorskip("triton")
    required_gib = max(spec.required_gib for spec in _CASES.values())
    total_bytes = torch.cuda.get_device_properties(0).total_memory
    if total_bytes < required_gib * _GIB:
        pytest.skip(
            f"Grouped QSA addressing checks require at least {required_gib} GiB CUDA memory "
            f"(device total: {total_bytes / _GIB:.1f} GiB)"
        )
    torch.cuda.empty_cache()

    environment = os.environ.copy()
    environment.pop("TRITON_INTERPRET", None)
    environment["OMP_NUM_THREADS"] = "1"
    root = str(Path(__file__).resolve().parents[3])
    existing_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = os.pathsep.join((root, existing_pythonpath)) if existing_pythonpath else root
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), *_CASES],
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _load_grouped_module() -> Any:
    name = "_relax_qsa_grouped_under_test"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    path = Path(__file__).resolve().parents[3] / "relax/models/qwen3_8/ops/qsa_mixed_ops/grouped.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _wait_for_free_cuda_memory(case: str, required_gib: int) -> None:
    required_bytes = required_gib * _GIB
    deadline = time.monotonic() + _FREE_MEMORY_WAIT_S
    while True:
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        if free_bytes >= required_bytes:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Grouped QSA {case!r} addressing check waited {_FREE_MEMORY_WAIT_S:.0f}s for "
                f"{required_gib} GiB free CUDA memory, but only {free_bytes / _GIB:.1f} GiB / "
                f"{total_bytes / _GIB:.1f} GiB is free"
            )
        time.sleep(_FREE_MEMORY_POLL_S)


def _check_addressing(case: str, grouped: Any) -> None:
    import triton

    assert torch.cuda.is_available(), "CUDA is required for compiled grouped QSA Triton kernels"
    spec = _CASES[case]

    group_size = spec.hq // spec.hk
    block_h = max(16, triton.next_power_of_2(group_size))

    # Compute exact IEEE FP32 reference on CPU from the BF16 inputs to avoid cuBLAS TF32 drift
    # and extra cuBLAS workspace VRAM allocation.
    torch.manual_seed(123)
    query_bf16 = (torch.randn(spec.hq, spec.head_dim) * 0.1).to(torch.bfloat16)
    keys_bf16 = (torch.randn(2, spec.hk, spec.head_dim) * 0.1).to(torch.bfloat16)
    values_bf16 = torch.randn(2, spec.hk, spec.head_dim).to(torch.bfloat16)
    upstream_bf16 = torch.randn(spec.hq, spec.head_dim).to(torch.bfloat16)

    query_ref = query_bf16.float().requires_grad_()
    keys_ref = keys_bf16[:, 0, :].float().requires_grad_()
    values_ref = values_bf16[:, 0, :].float().requires_grad_()
    scores = query_ref @ keys_ref.T * _SCALE
    expected = scores.softmax(-1) @ values_ref
    exp_dq, exp_dk, exp_dv = torch.autograd.grad(expected, (query_ref, keys_ref, values_ref), upstream_bf16.float())
    exp_lse = torch.logsumexp(scores.detach(), dim=1)

    _wait_for_free_cuda_memory(case, spec.required_gib)
    device = torch.device("cuda")
    q = k = v = do = o = lse = dq = dk = dv = indices = None
    try:
        q = torch.zeros((spec.tokens, spec.hq, spec.head_dim), device=device, dtype=torch.bfloat16)
        k = torch.zeros((spec.k_rows, spec.hk, spec.head_dim), device=device, dtype=torch.bfloat16)
        v = torch.zeros((spec.k_rows, spec.hk, spec.head_dim), device=device, dtype=torch.bfloat16)
        do = torch.zeros((spec.tokens, spec.hq, spec.head_dim), device=device, dtype=torch.bfloat16)
        o = torch.zeros((spec.tokens, spec.hq, spec.head_dim), device=device, dtype=torch.float32)
        lse = torch.full((spec.tokens, spec.hq), float("nan"), device=device, dtype=torch.float32)
        dq = torch.zeros((spec.tokens, spec.hq, spec.head_dim), device=device, dtype=torch.float32)
        dk = torch.zeros((spec.k_rows, spec.hk, spec.head_dim), device=device, dtype=torch.float32)
        dv = torch.zeros((spec.k_rows, spec.hk, spec.head_dim), device=device, dtype=torch.float32)
        indices = torch.full((spec.tokens, spec.width), -1, device=device, dtype=torch.int32)

        q[spec.token].copy_(query_bf16)
        k[spec.selected : spec.selected + 2].copy_(keys_bf16)
        v[spec.selected : spec.selected + 2].copy_(values_bf16)
        do[spec.token].copy_(upstream_bf16)
        indices[spec.token, 0] = spec.selected
        indices[spec.token, 1] = spec.selected + 1
        o[spec.token].fill_(float("nan"))
        dq[spec.token].fill_(float("nan"))

        kernel_kwargs = dict(
            HQ=spec.hq,
            HK=spec.hk,
            D=spec.head_dim,
            S=spec.width,
            G=group_size,
            BH=block_h,
            BK=spec.block_k,
            SCALE=_SCALE,
            BF16_PRODUCTS=False,
            num_warps=spec.num_warps,
            num_stages=spec.num_stages,
        )

        grouped._forward[(spec.tokens, spec.hk)](q, k, v, indices, o, lse, **kernel_kwargs)
        torch.cuda.synchronize()
        output = o[spec.token].cpu()
        actual_lse = lse[spec.token].cpu()

        # Feed independent exact O/LSE to backward, so forward cannot conceal a
        # separate backward bug (or cause a misleading backward failure).
        o[spec.token].copy_(expected.detach())
        lse[spec.token].copy_(exp_lse)
        grouped._backward[(spec.tokens, spec.hk)](q, k, v, indices, o, lse, do, dq, dk, dv, **kernel_kwargs)
        torch.cuda.synchronize()
        dq_actual = dq[spec.token].cpu()
        dk_actual = dk[spec.selected : spec.selected + 2, 0].cpu()
        dv_actual = dv[spec.selected : spec.selected + 2, 0].cpu()
    finally:
        del q, k, v, do, o, lse, dq, dk, dv, indices
        torch.cuda.empty_cache()

    mismatches = []
    checks = [
        ("output", output, expected.detach()),
        ("lse", actual_lse, exp_lse),
        ("dq", dq_actual, exp_dq),
        ("dk", dk_actual, exp_dk),
        ("dv", dv_actual, exp_dv),
    ]
    for name, actual, reference in checks:
        try:
            torch.testing.assert_close(actual, reference, rtol=1e-4, atol=2e-6)
        except AssertionError as error:
            mismatches.append(f"{name}: {error}")
    assert not mismatches, f"[{case}]\n" + "\n".join(mismatches)


def _run_cases(cases: tuple[str, ...]) -> None:
    grouped = _load_grouped_module()
    for case in cases:
        print(f"Running grouped QSA addressing case: {case}", flush=True)
        _check_addressing(case, grouped)


if __name__ == "__main__":
    _run_cases(tuple(sys.argv[1:]) or tuple(_CASES))
