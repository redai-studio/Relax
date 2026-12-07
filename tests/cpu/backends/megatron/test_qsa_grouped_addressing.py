# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Execute grouped QSA across signed-int32 element offsets without a GPU."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(sys.platform != "linux" or sys.maxsize <= 2**32, reason="Requires Linux 64-bit anonymous mmap")
@pytest.mark.parametrize("case", ["query_routes", "kv"])
def test_grouped_qsa_large_offsets_match_attention_and_gradients(case):
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", TRITON_INTERPRET="1", OMP_NUM_THREADS="1")
    root = str(Path(__file__).resolve().parents[4])
    environment["PYTHONPATH"] = os.pathsep.join((root, environment.get("PYTHONPATH", "")))
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), case],
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _check_addressing(case):
    import mmap

    import torch
    from triton.runtime.interpreter import _implicit_cvt, _patch_lang, interpreter_builder

    from relax.models.qwen3_8.ops.qsa_mixed_ops import grouped

    # Reserve virtual address space, touching only the selected rows. Center the
    # base pointer so wrapped negative int32 offsets also remain mapped: the old
    # kernel fails numerical assertions rather than crashing on a bad pointer.
    class SparseBuffer:
        def __init__(self, dtype=torch.float32):
            self.dtype = dtype
            self.element_size = torch.empty((), dtype=dtype).element_size()
            self.mapping = mmap.mmap(
                -1, (2**32 + 65536) * self.element_size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
            )
            self.pointer = self.row(0, 1)

        def row(self, offset, count):
            return torch.frombuffer(
                self.mapping, dtype=self.dtype, count=count, offset=(2**31 + offset) * self.element_size
            )

    token = 2**23 + 1 if case == "query_routes" else 0
    selected = 2**23 + 1 if case == "kv" else 0
    width = 256 if token else 2
    buffers = {name: SparseBuffer() for name in ("q", "k", "v", "o", "l", "do", "dq", "dk", "dv")}
    buffers["i"] = SparseBuffer(torch.int32)
    torch.manual_seed(123)
    query, keys = torch.randn(1, 256) * 0.1, torch.randn(2, 256) * 0.1
    values, upstream = torch.randn(2, 256), torch.randn(1, 256)
    for name, value, offset in (
        ("q", query, token * 256),
        ("k", keys, selected * 256),
        ("v", values, selected * 256),
        ("do", upstream, token * 256),
    ):
        buffers[name].row(offset, value.numel()).copy_(value.flatten())
    buffers["i"].row(token * width, width).fill_(-1)
    buffers["i"].row(token * width, 2).copy_(torch.tensor([selected, selected + 1], dtype=torch.int32))
    for name in ("o", "dq"):
        buffers[name].row(token * 256, 256).fill_(float("nan"))
    if token:
        buffers["i"].row(token * width - 2**32, width).fill_(-1)

    def invoke(kernel, names):
        # Select one logical program through Triton's interpreter scheduler.
        # Execute the actual product kernel; no program_id, arithmetic, memory
        # operations or gradients are mocked. Avoid visiting millions of rows.
        function = kernel.rewrite()
        scope = _patch_lang(function)
        interpreter_builder.set_grid_dim(token + 1, 1, 1)
        interpreter_builder.set_grid_idx(token, 0, 0)
        try:
            function(
                *[_implicit_cvt(buffers[name].pointer) for name in names.split()],
                HQ=1,
                HK=1,
                D=256,
                S=width,
                G=1,
                BH=16,
                BK=16,
                SCALE=0.0625,
                BF16_PRODUCTS=False,
            )
        finally:
            scope.restore()

    # FP32 pointers avoid the interpreter's BF16 dot limitation. This checks
    # element addressing and formulas, not the CUDA BF16 wrapper's numerics.
    query.requires_grad_()
    keys.requires_grad_()
    values.requires_grad_()
    scores = query @ keys.T * 0.0625
    expected = scores.softmax(-1) @ values
    gradients = torch.autograd.grad(expected, (query, keys, values), upstream)
    lse = torch.logsumexp(scores.detach(), dim=1)
    invoke(grouped._forward, "q k v i o l")
    output = buffers["o"].row(token * 256, 256).clone().reshape_as(expected)
    actual_lse = buffers["l"].row(token, 1).clone()
    # Feed independent correct O/LSE to backward, so forward cannot conceal a
    # separate backward bug (or cause a misleading backward failure).
    buffers["o"].row(token * 256, 256).copy_(expected.detach().flatten())
    buffers["l"].row(token, 1).copy_(lse)
    invoke(grouped._backward, "q k v i o l do dq dk dv")
    mismatches = []
    checks = [("output", output, expected), ("lse", actual_lse, lse)]
    for name, gradient, offset in zip(("dq", "dk", "dv"), gradients, (token * 256, selected * 256, selected * 256)):
        checks.append((name, buffers[name].row(offset, gradient.numel()).reshape_as(gradient), gradient))
    for name, actual, reference in checks:
        try:
            torch.testing.assert_close(actual, reference, rtol=1e-4, atol=2e-6)
        except AssertionError as error:
            mismatches.append(f"{name}: {error}")
    assert not mismatches, "\n".join(mismatches)


if __name__ == "__main__":
    _check_addressing(sys.argv[1])
