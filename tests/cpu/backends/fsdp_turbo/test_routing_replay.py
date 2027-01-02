# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Router replay wiring for padded and packed FSDPTurbo batches."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from relax.backends.fsdp_turbo.packed_sft import DocumentLayout
from relax.backends.fsdp_turbo.router_precision import _qwen4_router_forward_fp32
from relax.backends.fsdp_turbo.routing_replay import RouterReplayController, _global_rank
from relax.distributed.replay_manager import ReplayConfig, ReplayManager
from relax.utils.types import Sample


class _FakeController:
    def __init__(self, indices: torch.Tensor) -> None:
        self.indices = indices

    def get(self, layer_idx: int, num_rows: int) -> torch.Tensor:
        assert layer_idx == 7
        assert num_rows == self.indices.shape[0]
        return self.indices


class _FakeRouter(torch.nn.Module):
    def __init__(self, *, controller: _FakeController | None = None) -> None:
        super().__init__()
        self.hidden_dim = 4
        self.top_k = 2
        self.norm_topk_prob = False
        self.weight = torch.nn.Parameter(torch.eye(4) * 10.0)
        if controller is not None:
            self._routing_replay_controller = controller
            self._routing_replay_layer_idx = 7


def test_fp32_router_replays_recorded_expert_ids() -> None:
    hidden = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    recorded = torch.tensor([[2, 3], [3, 2]])
    router = _FakeRouter(controller=_FakeController(recorded))

    router_logits, scores, indices = _qwen4_router_forward_fp32(router, hidden)

    probs = torch.softmax(router_logits, dim=-1)
    assert torch.equal(indices, recorded)
    assert torch.allclose(scores, probs.gather(1, recorded))
    # The recorded ids must actually differ from the router's own top-k,
    # otherwise this test would not prove the controller is consumed.
    assert not torch.equal(indices, torch.topk(probs, router.top_k, dim=-1).indices)


def test_fp32_router_falls_back_to_topk_without_controller() -> None:
    hidden = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    router = _FakeRouter()

    router_logits, scores, indices = _qwen4_router_forward_fp32(router, hidden)

    expected_scores, expected_indices = torch.topk(torch.softmax(router_logits, dim=-1), router.top_k, dim=-1)
    assert torch.equal(indices, expected_indices)
    assert torch.allclose(scores, expected_scores)


def _strict_controller(*, num_layers: int = 3, num_experts: int = 4, top_k: int = 2) -> RouterReplayController:
    controller = RouterReplayController(strict=True)
    for layer_idx in range(num_layers):
        controller.register(layer_idx, SimpleNamespace(top_k=top_k, weight=torch.zeros(num_experts, 1)))
    return controller


def test_padded_replay_slices_each_sequence_before_flattening(monkeypatch: pytest.MonkeyPatch) -> None:
    # Only the identity of the KV partner is external. The controller handles
    # sample reordering, padding, layer selection and the contiguous split.
    group = object()
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda g: 2 if g is group else 1)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda g: 1 if g is group else 0)
    replay = _strict_controller(num_layers=1)
    first = torch.tensor([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
    second = torch.tensor([[3, 2], [3, 1], [3, 0], [2, 1], [2, 0], [1, 0], [0, 2]])
    replay.begin_padded(
        {"rollout_routed_experts": [first, second], "total_lengths": [7, 8]},
        [1, 0],
        8,
        torch.device("cpu"),
        kv_cp_group=group,
    )
    local = replay.get(0, 8).view(2, 4, 2)
    torch.testing.assert_close(local[0, :3], second[4:])
    torch.testing.assert_close(local[1, :2], first[4:])


def test_non_strict_row_mismatch_falls_back_to_router_topk() -> None:
    controller = RouterReplayController(strict=False)
    router = _FakeRouter(controller=controller)
    # One captured layer must match one registered router layer; a layer-7
    # registration would make the old padding path bail out on the layer-count
    # check instead of on the row mismatch this test is meant to catch.
    router._routing_replay_layer_idx = 0
    controller.register(0, router)

    # A 4-token sample with a single captured row (expected 3). Replaying it
    # would pad the supervised middle positions with expert 0.
    started = controller.begin_padded(
        {"rollout_routed_experts": [np.array([[2, 3]], dtype=np.int32)], "total_lengths": [4]},
        [0],
        max_len=4,
        device=torch.device("cpu"),
    )
    assert started is False

    hidden = torch.eye(4)
    router_logits, scores, indices = _qwen4_router_forward_fp32(router, hidden)
    expected_scores, expected_indices = torch.topk(torch.softmax(router_logits, dim=-1), router.top_k, dim=-1)
    assert torch.equal(indices, expected_indices)
    assert torch.allclose(scores, expected_scores)
    assert not torch.equal(indices, torch.tensor([[2, 3]] * 4))


def test_strict_row_mismatch_still_raises() -> None:
    controller = _strict_controller()

    with pytest.raises(ValueError, match="expected 3"):
        controller.begin_padded(
            {"rollout_routed_experts": [np.array([[2, 3]], dtype=np.int32)], "total_lengths": [4]},
            [0],
            max_len=4,
            device=torch.device("cpu"),
        )


def test_strict_padded_replay_accepts_unsupervised_placeholder_from_producer() -> None:
    recorded = (np.arange(18, dtype=np.int32).reshape(3, 3, 2) % 4).astype(np.int32)
    samples = [
        Sample(
            tokens=[10, 11, 12, 13],
            response_length=1,
            loss_mask=[1],
            rollout_routed_experts=recorded,
            status=Sample.Status.COMPLETED,
        ),
        Sample(
            tokens=[20, 21, 22, 23],
            response_length=1,
            loss_mask=[0],
            rollout_routed_experts=None,
            status=Sample.Status.COMPLETED,
        ),
    ]
    manager = ReplayManager(config=ReplayConfig(delivery="full"))
    payload = manager.build_tq_fields(samples, required_fields=frozenset({"rollout_routed_experts"}))
    routes = payload["rollout_routed_experts"]
    assert routes[1].shape == (3, 6)

    controller = _strict_controller()
    started = controller.begin_padded(
        {"rollout_routed_experts": routes, "total_lengths": [len(sample.tokens) for sample in samples]},
        [0, 1],
        max_len=4,
        device=torch.device("cpu"),
    )

    assert started
    replay = {layer: controller.get(layer, 8) for layer in range(3)}
    assert all(rows is not None for rows in replay.values())
    layer0 = replay[0].reshape(2, 4, 2)
    assert torch.equal(layer0[0, :3], torch.as_tensor(recorded[:, 0, :], dtype=torch.long))
    assert torch.equal(layer0[1, :3], torch.zeros((3, 2), dtype=torch.long))
    # The last token has no next-token label; its row is spread, not replayed.
    assert torch.equal(layer0[1, 3], torch.tensor([0, 1]))


def test_zero_response_placeholder_survives_pack_and_strict_replay() -> None:
    recorded = (np.arange(18, dtype=np.int32).reshape(3, 3, 2) % 4).astype(np.int32)
    samples = [
        Sample(
            tokens=[10, 11, 12, 13],
            response_length=1,
            loss_mask=[1],
            rollout_routed_experts=recorded,
            status=Sample.Status.COMPLETED,
        ),
        # A supported custom-generation output: prompt-only, no response tokens.
        Sample(
            tokens=[20],
            response_length=0,
            loss_mask=[],
            rollout_routed_experts=None,
            rollout_log_probs=[],
            reward=0,
            status=Sample.Status.COMPLETED,
        ),
    ]
    manager = ReplayManager(config=ReplayConfig(delivery="full"))
    routes = manager.build_tq_fields(samples, required_fields=frozenset({"rollout_routed_experts"}))[
        "rollout_routed_experts"
    ]
    # Only the zero-row property is the contract; pack() flattens the
    # trailing dims, so (0, 6) and (0, 3, 2) are equivalent here.
    assert routes[1].shape[0] == 0

    packed = manager.pack("rollout_routed_experts", routes)
    received = manager.receive("rollout_routed_experts", packed, device="cpu")
    assert received[0].shape == (3, 6)
    assert received[1].shape == (0, 6)

    controller = _strict_controller()
    started = controller.begin_padded(
        {"rollout_routed_experts": received, "total_lengths": [len(sample.tokens) for sample in samples]},
        [0, 1],
        max_len=4,
        device=torch.device("cpu"),
    )

    assert started
    layer0 = controller.get(0, 8)
    assert layer0 is not None
    layer0 = layer0.reshape(2, 4, 2)
    assert torch.equal(layer0[0, :3], torch.as_tensor(recorded[:, 0, :], dtype=torch.long))
    # The prompt-only sample has no supervised token; its single input row is
    # the spread placeholder the consumer installs for the last token.
    assert torch.equal(layer0[1, 0], torch.tensor([0, 1]))


def test_dump_filename_includes_global_rank(tmp_path) -> None:
    controller = _strict_controller()
    controller.dump_dir = str(tmp_path)
    controller._active = {0: torch.zeros((2, 2), dtype=torch.long)}

    controller._maybe_dump("padded", 7)

    path = tmp_path / f"routing_replay_rollout7_padded_rank{_global_rank()}.pt"
    assert path.exists()
    assert set(torch.load(path)) == {0}


def test_dump_filename_uses_initialized_global_rank(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 3)
    controller = _strict_controller()
    controller.dump_dir = str(tmp_path)
    controller._active = {0: torch.zeros((2, 2), dtype=torch.long)}

    controller._maybe_dump("packed", 7)

    assert (tmp_path / "routing_replay_rollout7_packed_rank3.pt").exists()


def _recorded_rows(lengths, *, num_layers=3, num_experts=4):
    """Deterministic per-layer ids in [0, num_experts) shaped [len - 1, layers, 2].

    The rollout capture records one row per input token except the last
    (the last token has no next-token label), matching _reshape_sample's contract.
    """
    rows = []
    for doc, length in enumerate(lengths):
        count = length - 1
        flat = (np.arange(count * num_layers * 2, dtype=np.int64) * 7 + 11 + doc) % num_experts
        rows.append(flat.astype(np.int32).reshape(count, num_layers, 2))
    return rows


@pytest.mark.parametrize("compress_ratio,expected_local", [(1, (2, 3)), (4, (4, 4))], ids=["ratio1", "ratio4"])
@pytest.mark.parametrize("rank", [0, 1])
def test_packed_replay_shards_rows_to_the_ulysses_cp_slice(rank: int, compress_ratio: int, expected_local) -> None:
    lengths = (4, 5)
    # compress_ratio 1 pads to cp_size multiples, so the documents become
    # (4, 6) across the two ranks. Ratio 4 is Qwen3.8's indexer_compress_ratio:
    # every document pads to a cp_size*4 multiple ((8, 8) here), so the length-4
    # document hands its placeholder row to rank 0 and fills rank 1 with pure
    # shard padding while the length-5 document keeps real rows on both ranks.
    layout = DocumentLayout(lengths, cp_size=2, cp_rank=rank, compress_ratio=compress_ratio)
    assert layout.local_lengths == expected_local
    recorded = _recorded_rows(lengths)
    controller = _strict_controller()

    started = controller.begin_packed(
        {"rollout_routed_experts": recorded, "total_lengths": list(lengths)},
        [0, 1],
        layout.lengths,
        torch.device("cpu"),
        cp_size=2,
        layout=layout,
    )

    assert started
    local_rows = sum(layout.local_lengths)
    layer0 = controller.get(0, local_rows)
    assert layer0 is not None
    # Without sharding the controller would expose the global 9 rows; with it
    # every layer holds exactly this rank's local slice.
    assert layer0.shape == (local_rows, 2)
    for layer in range(3):
        assert controller.get(layer, local_rows).shape == (local_rows, 2)

    for doc, (start, local_length) in enumerate(zip(layout.local_offsets, layout.local_lengths)):
        for row in range(local_length):
            # The shard narrows the CP-padded document, so local row r maps to
            # padded global row rank * local_length + r. Rows beyond the real
            # length are the shard's pad, and every document's last real row
            # is the spread placeholder installed before sharding.
            global_row = rank * local_length + row
            value = layer0[start + row]
            if global_row < lengths[doc] - 1:
                assert torch.equal(value, torch.as_tensor(recorded[doc][global_row, 0, :], dtype=torch.long))
            else:
                assert int(value.min()) >= 0 and int(value.max()) < 4


def test_packed_replay_cp_without_layout_is_rejected() -> None:
    controller = _strict_controller()

    with pytest.raises(ValueError, match="requires a document layout"):
        controller.begin_packed(
            {"rollout_routed_experts": _recorded_rows((4,)), "total_lengths": [4]},
            [0],
            (4,),
            torch.device("cpu"),
            cp_size=2,
        )


def test_packed_replay_layout_geometry_mismatch_is_rejected() -> None:
    layout = DocumentLayout((4, 5), cp_size=2, cp_rank=0, compress_ratio=1)
    controller = _strict_controller()

    with pytest.raises(ValueError, match="geometry must match"):
        controller.begin_packed(
            {"rollout_routed_experts": _recorded_rows((4, 5)), "total_lengths": [4, 5]},
            [0, 1],
            (4, 4),
            torch.device("cpu"),
            cp_size=2,
            layout=layout,
        )
