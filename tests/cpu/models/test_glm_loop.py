# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import torch
from torch import nn

from relax.models.glm_loop.loop import packed_positions, run_loop, two_bank_indices


def test_glm_loop_window_keeps_overlapping_keys_and_resets_per_document():
    starts = torch.tensor([0, 0, 0, 3, 3])
    topk = torch.tensor([[[0], [0], [2], [3], [3]]], dtype=torch.int32)
    indices = two_bank_indices(topk, starts, window=2)
    assert indices.tolist() == [[[0, -1, 5], [0, 5, 6], [2, 6, 7], [3, -1, 8], [3, 8, 9]]]
    shard = two_bank_indices(topk[:, 2:4], starts, window=2, row_start=2)
    assert shard.tolist() == [[[2, 6, 7], [3, -1, 8]]]


def test_glm_loop_mrope_advances_by_merged_grid_and_resets_after_image():
    tokens = torch.tensor([1, 9, 9, 9, 9, 2, 3])
    positions = packed_positions(tokens, torch.tensor([0, 0, 0, 0, 0, 0, 6]), torch.tensor([[1, 4, 4]]), 9, 2)
    assert positions.tolist() == [[0, 0, 0], [1, 1, 1], [1, 1, 2], [1, 2, 1], [1, 2, 2], [3, 3, 3], [0, 0, 0]]


def test_glm_loop_shared_weight_receives_both_passes_and_prefix_gradient():
    weight = torch.tensor(2.0, requires_grad=True)
    gates = nn.ModuleList([nn.Linear(1, 1), nn.Linear(1, 1)])
    for gate in gates:
        nn.init.zeros_(gate.weight)
        nn.init.zeros_(gate.bias)

    def layer(index, x, prefix):
        if prefix is None:
            return weight * x, weight * x
        return weight * x + prefix

    # Input 2, gates 1/2. First pass yields 1+w, second yields (1+w)^2/2+w.
    out = run_loop(torch.tensor([[2.0]]), gates, range(1), layer)
    out.backward()
    torch.testing.assert_close(out, torch.tensor([[6.5]]))
    torch.testing.assert_close(weight.grad, torch.tensor(4.0))
    torch.testing.assert_close(gates[0].bias.grad, torch.tensor([0.75]))
    torch.testing.assert_close(gates[1].bias.grad, torch.tensor([1.75]))


def test_glm_loop_projection_weights_are_sharded_on_attention_tp() -> None:
    from sglang.srt.runtime_context import get_parallel

    from relax.models.glm_loop.config import GlmLoopTextConfig
    from relax.models.glm_loop.sglang.model import LoopAttention

    config = GlmLoopTextConfig(
        hidden_size=32,
        num_attention_heads=8,
        q_lora_rank=16,
        kv_lora_rank=8,
        qk_nope_head_dim=8,
        qk_rope_head_dim=4,
        qk_head_dim=12,
        v_head_dim=8,
        rms_norm_eps=1e-6,
        indexer_types=["shared"],
    )
    with get_parallel().override(tp_rank=3, tp_size=4, attn_tp_rank=1, attn_tp_size=2):
        layer = LoopAttention(config, 0)

    # Each attention partition owns four heads, even when the experts span four ranks.
    assert layer.q_b_proj.weight.shape == (48, 16)
    assert layer.kv_b_proj.weight.shape == (64, 8)
    assert layer.o_proj.weight.shape == (32, 32)


def test_glm_loop_cached_queries_normalize_over_selected_prefix_and_window():
    from relax.models.glm_loop.sglang.attention import attend, select_prefix

    # Two new queries at positions 2 and 3. The last key would win both searches if future keys leaked.
    keys = torch.tensor([[-1.0, 0.0], [2.0, 0.0], [0.0, 3.0], [0.0, 5.0]])
    weights = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
    causal = torch.tensor([[True, True, True, False], [True, True, True, True]])
    selected = select_prefix(torch.eye(2).expand(2, -1, -1), keys, weights, causal, topk=1)
    assert selected.nonzero().tolist() == [[0, 1], [1, 3]]

    # The recurrent cache starts at position 1. At position 3, both banks contribute their own value for key 3.
    recent = torch.tensor([[1.0, 0.0], [0.0, 1.0], [3.0, 2.0]])
    query = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    actual = attend(query, keys, selected, recent, window=2, rank=1, scale=0.5)
    visible = torch.stack((torch.stack((keys[1], recent[0], recent[1])), torch.stack((keys[3], recent[1], recent[2]))))
    expected = nn.functional.scaled_dot_product_attention(query.transpose(0, 1), visible, visible[:, :, :1], scale=0.5)
    torch.testing.assert_close(actual, expected.transpose(0, 1))


def test_glm_loop_decode_selection_preserves_physical_slots_in_a_mixed_batch() -> None:
    from relax.models.glm_loop.sglang.attention import decode_slots, select_slots

    # The first request has one valid slot. Its unused entries point at the largest key.
    slots = torch.tensor([[3, 7, 7, 7], [6, 1, 7, 2]], dtype=torch.int32)
    prefix, window = decode_slots(slots, torch.tensor([1, 4], dtype=torch.int32), window=2)
    keys = torch.arange(8).float().view(8, 1)
    selected = select_slots(torch.ones(2, 1, 1), keys, torch.ones(2, 1), prefix, topk=2)
    assert selected.tolist() == [[3, -1], [7, 6]]
    assert window.tolist() == [[-1, 3], [7, 2]]

    # A replay can have only short requests even when the captured table is wider than topk.
    prefix, _ = decode_slots(slots, torch.tensor([2, 1], dtype=torch.int32), window=2)
    selected = select_slots(torch.ones(2, 1, 1), keys, torch.ones(2, 1), prefix, topk=2)
    assert selected.tolist() == [[3, 7], [6, -1]]
