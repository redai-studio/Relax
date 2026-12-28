# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Cross-device position generation for SenseNova SFT."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for cross-device position tests")
def test_abs_positions_on_cuda_from_cpu_grid() -> None:
    pytest.importorskip("torchvision")
    from relax.models.sensenova.processing import build_abs_positions_from_grid_hw

    grid = torch.tensor([[2, 2], [1, 3]], device="cpu")
    x, y = build_abs_positions_from_grid_hw(grid, device="cuda")
    assert x.device.type == "cuda"
    assert y.device == x.device
    assert x.cpu().tolist() == [0, 1, 0, 1, 0, 1, 2]
    assert y.cpu().tolist() == [0, 0, 1, 1, 0, 0, 0]
    assert grid.device.type == "cpu"
