# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Two-rank NCCL regressions for Engram THD CP and TP-SP execution.

One spawned pair of workers runs all CP and TP-SP scenarios in order, checking
outputs and gradients against the independent per-sample reference and verifying
model-parallel and process-group teardown.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest


torch = pytest.importorskip("torch")
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402


pytestmark = pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="Engram CP/TP-SP THD regression requires two CUDA GPUs",
)

# Keep these cases aligned with tests/models/deepseekv41/test_mhc_engram_gpu.py.
_CASES = (
    ("cp", (7, 1, 11), "cross_cp_boundary"),
    ("cp", (3, 1, 5), "padding_only_rank"),
    ("tp_sp", (7, 1, 11), "cross_cp_boundary"),
    ("tp_sp", (3, 1, 5), "padding_only_rank"),
)


def _worker(rank: int, init_method: str, root: str) -> None:
    from megatron.core import parallel_state

    # Import lazily so collection can report the GPU guard without Megatron.
    from tests.models.deepseekv41.test_mhc_engram_gpu import _check_engram_thd

    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dist.init_process_group(
        "nccl",
        init_method=init_method,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        for mode, segments, name in _CASES:
            torch.manual_seed(41017)
            torch.cuda.manual_seed(41017)
            # Each scenario and rank gets its own checkpoint directory so a
            # later write cannot replace a table still mapped by a prior case.
            checkpoint = Path(root) / f"rank{rank}" / f"{mode}_{name}"
            checkpoint.mkdir(parents=True, exist_ok=True)
            _check_engram_thd(checkpoint, mode, segments)
            assert not parallel_state.model_parallel_is_initialized(), (
                f"rank {rank}: model parallel state survived teardown for {mode}/{segments}"
            )
    finally:
        if parallel_state.model_parallel_is_initialized():
            parallel_state.destroy_model_parallel()
        if dist.is_initialized():
            dist.destroy_process_group()
    assert not dist.is_initialized(), f"rank {rank}: process group survived teardown"


def test_engram_thd_parallel_gpu_forward_and_gradients(tmp_path: Path) -> None:
    pytest.importorskip("megatron.core")
    mp.spawn(
        _worker,
        args=((tmp_path / "nccl").as_uri(), str(tmp_path)),
        nprocs=2,
        join=True,
    )
