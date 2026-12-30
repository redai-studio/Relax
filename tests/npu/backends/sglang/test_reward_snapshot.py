# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Exercise the NPU image's snapshot protocol using real Linux memfds."""

import os

import pytest
import torch
from sglang.srt.hardware_backend.npu import reward_snapshot


@pytest.mark.parametrize("same_bytes", [True, False])
def test_reward_snapshot_reuses_only_identical_shards(monkeypatch, tmp_path, same_bytes):
    # Isolate NPU layout selection. Saving, comparing, sealing and restoring use the real implementation.
    monkeypatch.setattr(reward_snapshot, "_eligible_parameters", lambda model: list(model.named_parameters()))
    tmp_path.chmod(0o700)
    first = torch.nn.Linear(1024, 1, bias=False)
    second = torch.nn.Linear(1024, 1, bias=False)
    with torch.no_grad():
        first.weight.zero_()
        second.weight.zero_()
        if not same_bytes:
            second.weight[0, -1] = -0.0  # Numerically equal, different bytes.
    expected = second.weight.detach().clone()
    owner = reward_snapshot.RewardSnapshot(first, tmp_path, ("judge", 0))
    peer = reward_snapshot.RewardSnapshot(second, tmp_path, ("judge", 0))
    try:
        owner.save()
        peer.save()
        assert os.path.sameopenfile(owner.fd, peer.fd) == same_bytes
        owner.close()
        with torch.no_grad():
            second.weight.fill_(42)
        peer.restore()
        assert torch.equal(second.weight.view(torch.uint8), expected.view(torch.uint8))
    finally:
        owner.close()
        peer.close()
