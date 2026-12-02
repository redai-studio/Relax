# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Order exact QSA scores on SM103 with a stable block-ID tie break."""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch import Tensor


TOPK = 512
PROPOSALS = 544


@triton.jit
def encode_score(value):
    # Spread the busiest FP32 exponent bins over more radix buckets. The
    # transform is strictly increasing over the full nonnegative score range.
    bits = value.to(tl.int32, bitcast=True)
    base: tl.constexpr = 0x40A00000 - (1 << 23)
    clipped = tl.maximum(0, tl.minimum(1 << 24, bits - base)).to(tl.uint32)
    ordinal = bits.to(tl.uint32) + 0x00800000 + clipped * (0x7C000000 >> 24)
    return tl.where((ordinal & 0x80000000) != 0, ordinal ^ 0x80000000, ~ordinal).to(tl.float32, bitcast=True)


@lru_cache(maxsize=1)
def _rank_library() -> ctypes.CDLL:
    """Load the ranker for this worker's build fingerprint."""
    from relax.distributed.ray.kernel_cache import compute_build_fingerprint

    source = Path(__file__).with_suffix(".cu")
    cuda = Path(os.environ.get("CUDA_HOME") or "/usr/local/cuda")
    nvcc = str(cuda / "bin/nvcc")
    flags = ["-std=c++17", "-O3", "--shared", "-Xcompiler", "-fPIC", "-arch=sm_103", f"-I{cuda}/include/cccl"]
    version = subprocess.check_output([nvcc, "--version"])
    digest = hashlib.sha256(source.read_bytes() + version + repr(flags).encode()).hexdigest()[:24]
    fingerprint = os.environ.get("RELAX_KERNEL_CACHE_BUILD_FINGERPRINT") or compute_build_fingerprint()
    scope = hashlib.sha256(fingerprint.encode()).hexdigest()
    cache_root = Path(os.environ.get("RELAX_KERNEL_CACHE_DIR") or Path.home() / ".cache" / "relax")
    cache = cache_root / "qsa-topk" / scope
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    artifact = cache / f"ordinal-{digest}.so"
    with (cache / f"{digest}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not artifact.exists():
            with tempfile.TemporaryDirectory(dir=cache) as build_dir:
                library_path = Path(build_dir) / artifact.name
                subprocess.run([nvcc, *flags, str(source), "-o", str(library_path)], check=True)
                library_path.replace(artifact)
    library = ctypes.CDLL(str(artifact))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    library.ordinal_rank.argtypes = [ptr, ptr, ptr, ptr, integer, integer, ptr]
    library.ordinal_rank.restype = integer
    library.short_rank.argtypes = [ptr, ptr, ptr, integer, integer, integer, ptr]
    library.short_rank.restype = integer
    return library


def order_short_rows(scores: Tensor, lengths: Tensor, output: Tensor, width: int) -> None:
    status = _rank_library().short_rank(
        scores.data_ptr(),
        lengths.data_ptr(),
        output.data_ptr(),
        *scores.shape,
        width,
        torch.cuda.current_stream(scores.device).cuda_stream,
    )
    if status:
        raise RuntimeError(f"Short-row QSA rank CUDA launch failed with status {status}")


class OrdinalOrder:
    """Reuse FlashInfer proposal and overflow storage across batches of one
    document."""

    def __init__(self, device: torch.device, rows: int, matrix_entries: int) -> None:
        from flashinfer.topk import get_topk_module

        self.overflow = torch.empty(4 * matrix_entries, device=device, dtype=torch.int32)
        self.hints = torch.empty((rows, PROPOSALS), device=device, dtype=torch.int32)
        self.top = get_topk_module()

    def select(self, scores: Tensor, lengths: Tensor, offsets: Tensor, output: Tensor) -> None:
        from flashinfer.topk import get_fast_topk_clusters

        rows, stride = scores.shape
        hints = self.hints[:rows]
        self.top.fast_topk_clusters_exact_ragged_transform(
            scores,
            hints,
            lengths,
            offsets,
            None,
            self.overflow[: 4 * rows * stride].view(rows, 4 * stride),
            PROPOSALS,
            768,
            get_fast_topk_clusters(rows),
            False,
        )
        # The exact proposal can still omit lower block IDs tied at the cutoff.
        # ordinal_rank scans the full visible row for that tie when necessary.
        status = _rank_library().ordinal_rank(
            scores.data_ptr(),
            hints.data_ptr(),
            lengths.data_ptr(),
            output.data_ptr(),
            rows,
            stride,
            torch.cuda.current_stream(scores.device).cuda_stream,
        )
        if status:
            raise RuntimeError(f"Exact QSA ordinal rank CUDA launch failed with status {status}")
