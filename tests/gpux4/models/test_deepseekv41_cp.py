# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp

from tests.models.deepseekv41.test_attention_gpu import _check_packed_attention, requires_e4m3


@requires_e4m3
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="DeepSeek V4.1 CP regression requires four GPUs")
@pytest.mark.parametrize(
    "lengths,total",
    [
        pytest.param((37, 158), 256, id="full-gather"),
        # 128 rows per rank exceed the 127-row halo. Rank 3 has only padding
        # and must still participate in every backward collective.
        pytest.param((37, 290), 512, id="halo-empty-rank"),
    ],
)
def test_packed_attention_cp_gradients(tmp_path: Path, lengths: tuple[int, int], total: int) -> None:
    init_method = (tmp_path / "rendezvous").as_uri()
    mp.spawn(_check_packed_attention, args=(4, init_method, lengths, total), nprocs=4, join=True)
