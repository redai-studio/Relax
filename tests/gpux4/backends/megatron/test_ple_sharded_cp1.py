# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CP1 still needs separate PLE state for each recomputed microbatch."""

import pytest
import torch
import torch.multiprocessing as mp

from tests.backends.megatron.test_ple_sharded_ddp import _worker


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="requires 4 GPUs with the patched Megatron PLE image")
def test_ple_sharded_cp1_matches_native_ddp_gradients_under_recompute(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "ple-cp1-ddp").as_uri(), 1), nprocs=4, join=True)
