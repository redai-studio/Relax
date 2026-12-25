"""Replay compact host-side indices as gather-compatible micro-batches."""

import pytest
import torch

from relax.distributed.replay_manager.backend import megatron


@pytest.fixture
def replay_type(monkeypatch):
    monkeypatch.setattr(megatron.RoutingReplay, "all_routing_replays", [])
    return megatron.RoutingReplay


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the pinned-memory allocator")
def test_routing_replay_record_pins_int32_and_replays_long_on_current_gpu(replay_type, monkeypatch) -> None:
    monkeypatch.setattr(megatron.device_utils, "make_current_torch_device", lambda: torch.device("cuda", 0))
    replay = replay_type()
    recorded = torch.tensor([[7, 2], [4, 0]], dtype=torch.int32)

    replay.record(recorded)

    assert replay.top_indices_list[0].dtype == torch.int32
    assert replay.top_indices_list[0].device.type == "cpu"
    assert replay.top_indices_list[0].is_pinned()
    for actual in (replay.pop_forward(), replay.pop_backward()):
        assert actual.dtype == torch.int64 and actual.is_cuda
        assert torch.equal(actual.cpu(), recorded.long())
