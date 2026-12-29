# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Router replay wiring for the fsdp_turbo Qwen4-Exp FP32 router."""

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


class Glm5NextTextTopkRouter(torch.nn.Module):
    """Minimal stand-in matching FSDPTurbo's Glm5NextTextTopkRouter signature."""

    def __init__(self, *, hidden_dim: int = 4, num_experts: int = 6, top_k: int = 2) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm_topk_prob = True
        self.routed_scaling_factor = 2.5
        self.weight = torch.nn.Parameter(
            (
                torch.arange(num_experts * hidden_dim, dtype=torch.float32).reshape(num_experts, hidden_dim) * 0.1
                - 0.8
            ).to(torch.bfloat16)
        )
        self.orig_calls = 0

    def forward(self, hidden_states: torch.Tensor):
        self.orig_calls += 1
        flat = hidden_states.view(-1, self.hidden_dim)
        logits = torch.nn.functional.linear(flat.float(), self.weight.float())
        scores = logits.sigmoid()
        vals, idx = torch.topk(scores, k=self.top_k, dim=-1)
        vals = (vals / (vals.sum(dim=-1, keepdim=True) + 1e-20)) * self.routed_scaling_factor
        return logits, vals, idx


def test_glm5_next_router_replay_install_grad_and_fallback() -> None:
    from relax.backends.fsdp_turbo.routing_replay import install_router_replay

    class _FakeGlmModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Mirror GLM-5.3-Flash: layers 0..2 dense, layers 3..4 MoE (5 layers total).
            self.language_model = torch.nn.Module()
            layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(3)])
            for _ in range(2):
                layer = torch.nn.Module()
                mlp = torch.nn.Module()
                mlp.gate = Glm5NextTextTopkRouter()
                layer.mlp = mlp
                layers.append(layer)
            self.language_model.layers = layers

    model = _FakeGlmModel()
    args = SimpleNamespace(
        routing_replay_allow_mismatch=False,
        routing_replay_log_steps=1,
        routing_replay_dump_dir=None,
        sglang_enable_eplb=False,
    )
    controller = install_router_replay(model, args)
    assert sorted(controller.routers) == [3, 4]

    # SGLang captures all 5 decoder layers (dense layers 0..2 are zero placeholders, MoE at 3..4).
    recorded = np.zeros((3, 5, 2), dtype=np.int32)
    recorded[:, 3, :] = [[0, 1], [1, 2], [2, 0]]
    recorded[:, 4, :] = [[3, 0], [0, 2], [1, 3]]
    started = controller.begin_padded(
        {"rollout_routed_experts": [recorded], "total_lengths": [4]},
        [0],
        max_len=4,
        device=torch.device("cpu"),
    )
    assert started

    fixed_hidden = torch.tensor(
        [
            [
                [0.5, -1.25, 0.75, 0.25],
                [-0.5, 0.875, -0.375, 1.5],
                [1.125, 0.25, -1.0, -0.625],
                [0.25, 0.5, 0.75, -0.25],
            ]
        ],
        dtype=torch.bfloat16,
    )
    hidden = fixed_hidden.clone().requires_grad_(True)
    gate3 = model.language_model.layers[3].mlp.gate
    logits, weights, indices = gate3(hidden)
    assert gate3.orig_calls == 0
    expected_ids = torch.as_tensor(recorded[:, 3, :], dtype=torch.long)
    assert torch.equal(indices[:3], expected_ids)

    # Independent FP32 reference computed from cloned BF16 inputs and weights
    # (catches projection bugs, missing FP32 casts, and gradient mismatches).
    loss_scale = torch.tensor([1.0, -2.0], dtype=torch.float32)
    (weights[:3] * loss_scale).sum().backward()

    ref_hidden = fixed_hidden.clone().requires_grad_(True)
    ref_weight = gate3.weight.detach().clone().requires_grad_(True)
    ref_logits = torch.nn.functional.linear(ref_hidden.view(-1, 4)[:3].float(), ref_weight.float())
    ref_scores = ref_logits.sigmoid().gather(1, expected_ids)
    ref_weights = (ref_scores / (ref_scores.sum(dim=-1, keepdim=True) + 1e-20)) * 2.5
    (ref_weights * loss_scale).sum().backward()

    assert logits.dtype == torch.float32 and weights.dtype == torch.float32
    assert torch.allclose(logits[:3], ref_logits, atol=1e-6, rtol=1e-6)
    assert torch.allclose(weights[:3], ref_weights, atol=1e-6, rtol=1e-6)
    assert gate3.weight.grad is not None and hidden.grad is not None
    assert torch.allclose(gate3.weight.grad.float(), ref_weight.grad.float(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(hidden.grad.float(), ref_hidden.grad.float(), atol=1e-5, rtol=1e-5)

    # Once cleared, router transparently falls back to its original forward.
    controller.clear()
    _, _, orig_idx = gate3(hidden.detach())
    assert gate3.orig_calls == 1
    assert orig_idx.shape == (4, 2)


def test_fsdp_turbo_true_on_policy_validation_and_inline_loss(monkeypatch) -> None:
    from relax.backends.fsdp_turbo.model_utils import consistency_reference_stats, grpo_microbatch_loss
    from relax.backends.fsdp_turbo.turbo_config_utils import validate_fsdp_turbo_args

    base_args = SimpleNamespace(
        loss_type="policy_loss",
        use_routing_replay=True,
        use_rollout_routing_replay=True,
        save_interval=100,
        max_actor_ckpt_to_keep=1,
        task_type="causal_lm",
        colocate=True,
        fully_async=False,
        hybrid=False,
        sft_predict_interval=None,
        kl_coef=0.0,
        use_kl_loss=False,
        advantage_estimator="grpo",
        rollout_external=False,
        sglang_pp_size=1,
        sglang_dp_size=1,
        rollout_batch_size=2,
        n_samples_per_prompt=2,
        global_batch_size=4,
        normalize_advantages=False,
        use_opd=False,
        use_opsm=False,
        custom_pg_loss_reducer_function_path=None,
        true_on_policy_mode=True,
        use_rollout_logprobs=False,
        num_iters_per_train_update=1,
        max_staleness=0,
        keep_old_actor=False,
        eps_clip=0.2,
        eps_clip_high=0.28,
        eps_clip_c=None,
        calculate_per_token_loss=True,
        rollout_temperature=1.0,
        get_mismatch_metrics=True,
        use_tis=False,
        use_rollout_entropy=False,
        entropy_coef=0.0,
        turbo_config="dummy.yaml",
    )
    validate_fsdp_turbo_args(base_args)

    bad_args = SimpleNamespace(**vars(base_args))
    bad_args.num_iters_per_train_update = 2
    with pytest.raises(ValueError, match="num-iters-per-train-update 1"):
        validate_fsdp_turbo_args(bad_args)

    # Verify grpo_microbatch_loss with true_on_policy_mode=True matches precomputed log_probs
    # (same loss, same grad, ratio_clipped_frac == 0, and exact mismatch metrics without rollout_data["log_probs"]).
    torch.manual_seed(0)
    proj = torch.nn.Linear(4, 5, bias=False)
    x = torch.randn(1, 5, 4)

    class _TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = proj
            self.config = SimpleNamespace(relax_performance=SimpleNamespace(use_packing=False))

    model = _TinyModel()

    def _fake_forward(m, input_ids, attention_mask, temperature=1.0, entropy_stash=None, **kw):
        logits = m.proj(x) / temperature
        return torch.log_softmax(logits[:, :-1], dim=-1).gather(2, input_ids[:, 1:, None]).squeeze(-1)

    monkeypatch.setattr("relax.backends.fsdp_turbo.model_utils._forward_token_log_probs", _fake_forward)
    monkeypatch.setattr(
        "relax.backends.fsdp_turbo.model_utils.get_sft_model_options",
        lambda _m: SimpleNamespace(use_supervised_projection=False),
    )

    tokens = [torch.tensor([1, 2, 3, 4, 0])]
    rollout_lp = [torch.tensor([-1.5, -1.7, -1.3])]
    masks = [torch.tensor([1.0, 1.0, 1.0])]
    advs = [torch.tensor([0.5, -0.25, 0.75])]

    # Inline true_on_policy_mode run (NO rollout_data["log_probs"]).
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, group=None: None)
    rd_inline = {
        "tokens": tokens,
        "total_lengths": [5],
        "response_lengths": [3],
        "loss_masks": masks,
        "advantages": advs,
        "rollout_log_probs": rollout_lp,
    }
    shifts_inline = consistency_reference_stats(rd_inline, torch.device("cpu"), group=None)
    assert shifts_inline is not None and shifts_inline["logprob_x"] == pytest.approx(shifts_inline["logprob_y"])
    proj.zero_grad()
    loss_inline, m_inline = grpo_microbatch_loss(
        model, base_args, rd_inline, [0], torch.device("cpu"), consistency_shifts=shifts_inline
    )
    loss_inline.backward()
    grad_inline = proj.weight.grad.clone()

    # Precomputed reference run (true_on_policy_mode=False with exact precomputed log_probs).
    ref_args = SimpleNamespace(**vars(base_args))
    ref_args.true_on_policy_mode = False
    with torch.no_grad():
        pre_lp = _fake_forward(model, tokens[0].unsqueeze(0), None)[0, 1:4].clone()
    rd_ref = {**rd_inline, "log_probs": [pre_lp]}
    shifts_ref = consistency_reference_stats(rd_ref, torch.device("cpu"), group=None)
    proj.zero_grad()
    loss_ref, m_ref = grpo_microbatch_loss(
        model, ref_args, rd_ref, [0], torch.device("cpu"), consistency_shifts=shifts_ref
    )
    loss_ref.backward()
    grad_ref = proj.weight.grad.clone()

    assert m_inline["ratio_clipped_frac"] == 0.0
    assert torch.allclose(loss_inline, loss_ref, atol=1e-6)
    assert torch.allclose(grad_inline, grad_ref, atol=1e-6)
    assert m_inline["train_rollout_logprob_abs_sum_0"] == pytest.approx(
        m_ref["train_rollout_logprob_abs_sum_0"], abs=1e-6
    )
