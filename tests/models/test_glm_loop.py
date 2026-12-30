# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GLM Loop sparse decode requires CUDA")
def test_glm_loop_decode_combines_selected_prefix_and_recurrent_window() -> None:
    from relax.models.glm_loop.sglang.decode import sparse_decode

    torch.manual_seed(17)
    query = torch.randn(8, 2, 576, device="cuda", dtype=torch.bfloat16)
    first = torch.randn(96, 704, device="cuda", dtype=torch.bfloat16)
    second = torch.randn(96, 576, device="cuda", dtype=torch.bfloat16)
    first[0] = second[0] = torch.nan  # An unwritten padding slot must never contribute to PV.
    # Row zero has an empty second split. Row one reads slot 20 from both banks.
    prefix = torch.tensor([[9] + [-1] * 64, list(range(20, 85))], device="cuda", dtype=torch.int32)
    window = torch.tensor([[-1, 9], [7, 20]], device="cuda", dtype=torch.int32)
    scale = 256**-0.5
    for recent in (None, window):
        actual = sparse_decode(query, first, prefix, second, recent, scale)
        for row, visible in enumerate((first[9:10, :576], first[20:85, :576])):
            if recent is not None:
                visible = torch.cat((visible, second[9:10] if row == 0 else second[[7, 20]]))
            logits = query[:, row].float() @ visible.float().T * scale
            expected = logits.softmax(-1) @ visible[:, :512].float()
            torch.testing.assert_close(actual[:, row].float(), expected, rtol=0.01, atol=0.005)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GLM Loop paged indexer requires CUDA")
def test_glm_loop_paged_topk_masks_short_rows_and_returns_physical_slots() -> None:
    from relax.models.glm_loop.sglang.attention import decode_slots, select_slots

    query = torch.zeros((3, 32, 128), dtype=torch.bfloat16, device="cuda")
    query[:, 0, 0] = query[:, 1, 1] = 1
    weights = torch.zeros((3, 32), device="cuda")
    weights[:, 0] = 1
    weights[:, 1] = -1
    keys = query.new_zeros((8192, 704))[:, 576:]
    keys[:, 0] = 1
    # Slot 37 scores zero after the per-head ReLU. Without ReLU it would outrank every other key.
    keys[37, 0], keys[37, 1] = -1, -4
    # More than 4096 keys share the same coarse bin. The final 2048 have the largest scores.
    keys[-2048:, 0] = 1.125
    ids = torch.arange(8192, device="cuda", dtype=torch.int32)
    table = ids.repeat(3, 1)
    table[:, :2049] = ids[:2049].roll(11)
    lengths = torch.tensor([1, 2049, 8192], dtype=torch.int32, device="cuda")
    prefix, _ = decode_slots(table, lengths, window=128)
    selected = select_slots(query, keys, weights, prefix, 2048, lengths)

    assert selected[0, 0] == table[0, 0] and (selected[0, 1:] == -1).all()
    torch.testing.assert_close(selected[1].sort().values, ids[:2049][ids[:2049] != 37])
    torch.testing.assert_close(selected[2].sort().values, ids[-2048:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GLM Loop rotary cache writes require CUDA")
def test_glm_loop_rotary_writes_only_the_selected_mla_rows() -> None:
    from relax.models.glm_loop.sglang.attention import rotate
    from relax.models.glm_loop.sglang.decode import rope_and_cache

    torch.manual_seed(31)
    query = torch.randn(2, 3, 512, dtype=torch.bfloat16, device="cuda")
    q_rot = query.new_empty(3, 2, 320).normal_()[:, :, 256:]
    kv, k_rot = query.new_empty(3, 576).normal_().split((512, 64), dim=-1)
    angles = torch.randn(3, 1, 32, device="cuda")
    rope = angles.cos(), angles.sin()
    slots = torch.tensor([7, 1, 3], dtype=torch.int32, device="cuda")
    bank = query.new_empty(8, 704).normal_()
    expected = bank.clone()
    expected[slots, :576] = torch.cat((kv, rotate(k_rot[:, None], *rope).squeeze(1)), dim=-1)
    packed = torch.cat((query, rotate(q_rot, *rope).transpose(0, 1)), dim=-1)
    actual = rope_and_cache(query, q_rot, kv, k_rot, *rope, bank, slots)
    torch.testing.assert_close(actual, packed, rtol=0, atol=0)
    torch.testing.assert_close(bank, expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="GLM Loop uses FlashMLA training targets on SM90",
)
def test_glm_loop_indexer_target_uses_full_flashmla_denominator() -> None:
    from relax.models.glm_loop.indexer import indexer_target

    flash_mla = pytest.importorskip("flash_mla")
    torch.manual_seed(17)
    query = torch.randn(2, 64, 576, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(262, 576, device="cuda", dtype=torch.bfloat16)
    indices = torch.full((2, 256), -1, device="cuda", dtype=torch.int32)
    indices[:, :131] = torch.arange(1, 262, 2, device="cuda")
    scale = 256**-0.5
    _, _, lse = flash_mla.flash_mla_sparse_fwd(query, key[:, None], indices[:, None], scale, d_v=512, attn_sink=None)

    # The first query spans two tiles. The second is packing padding with a valid attention output.
    indices[1].fill_(-1)
    actual = indexer_target(query, key, indices, lse, scale)
    scores = query[0].float() @ key[1::2].float().T * scale
    expected = torch.zeros_like(actual)
    expected[0, :131] = scores.softmax(-1).sum(0)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
