# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="Requires one Ascend 910C NPU")
@torch.inference_mode()
def test_deepseek_v41_decode_refreshes_captured_smla_tables() -> None:
    from sgl_kernel_npu.operators.attention import sparse_flash_mla_metadata
    from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import DeepseekV4AscendAttnBackend

    if not torch.npu.get_device_name(0).startswith("Ascend910_93"):
        pytest.skip("The BF16 SMLA path requires Ascend 910C")

    # Exercise the real capture and replay metadata producers without loading a model or starting TP workers.
    backend = DeepseekV4AscendAttnBackend.__new__(DeepseekV4AscendAttnBackend)
    backend._dsv4_has_low_ratio = True
    backend._dsv4_unique_compress_ratios = [0, 2, 1]
    backend._dsv4_q_head_num = 8
    backend._dsv4_head_dim = 512
    backend._dsv4_index_topk = 512
    backend._dsv4_sliding_window_size = 128
    backend.graph_metadata = {
        f"dsv41_index_page_table_c{ratio}": torch.zeros((16, 64), dtype=torch.int32, device="npu") for ratio in (1, 2)
    }

    for bs in (16, 8):
        cu_q = torch.arange(bs + 1, dtype=torch.int32, device="npu")
        lengths = torch.ones(bs, dtype=torch.int32, device="npu")
        fm = SimpleNamespace(actual_seq_lengths_q_pa=cu_q, actual_seq_lengths_kv=lengths)
        batch = SimpleNamespace(batch_size=bs, seq_lens=lengths)
        backend._init_dsv41_graph_metadata(fm, bs, 1, lengths.device, forward_batch=batch)
        backend.forward_metadata = fm
        captured = dict(fm.kernel_metadata)
        for buf in captured.values():
            buf.fill_(-1)

        # Captured kernels keep the original addresses. A replacement tensor on replay would leave them stale.
        lengths.copy_(torch.arange(bs, device="npu", dtype=torch.int32) + 128)
        backend._refresh_graph_kernel_metadata(SimpleNamespace(fm=fm, forward_batch=batch))
        for ratio, key in ((0, "win_metadata"), (1, "c1a_metadata"), (2, "c2a_metadata")):
            expected = sparse_flash_mla_metadata(
                8,
                1,
                512,
                batch_size=bs,
                cu_seqlens_q=cu_q,
                has_ori_kv=True,
                seqused_ori_kv=lengths,
                has_cmp_kv=ratio > 0,
                cmp_topk=512 if ratio else 0,
                cmp_ratio=ratio or 1,
                seqused_cmp_kv=lengths // ratio if ratio else None,
                cmp_residual_kv=lengths % 2 if ratio == 2 else None,
                ori_mask_mode=4,
                cmp_mask_mode=3 if ratio else 0,
                ori_win_left=127,
                ori_win_right=0,
                layout_q="TND",
                layout_kv="PA_BBND",
            )
            torch.testing.assert_close(captured[key], expected, rtol=0, atol=0)


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="Requires one Ascend 910C NPU")
@torch.inference_mode()
def test_deepseek_v41_decode_compacts_pairs_without_overwriting_live_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    from sglang.srt.environ import envs
    from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import DeepseekV4AscendAttnBackend
    from sglang.srt.hardware_backend.npu.dsv4 import dsv41_decode

    # A padded replay has one fewer cache location than sequence lengths. The first row is idle and
    # slot 127 belongs to the reserved page. The two complete pairs must survive in request order.
    lengths = torch.tensor([0, 1, 2, 3, 4, 5, 6, 8], dtype=torch.int32, device="npu")
    loc = torch.tensor([999, 129, 132, 131, 127, 135, 260], dtype=torch.int64, device="npu")
    fm = SimpleNamespace(
        start_pos=torch.empty_like(lengths),
        seqused=torch.empty_like(lengths),
        positions_cmp_padding_c1=torch.empty_like(lengths, dtype=torch.int64),
        positions_cmp_padding_c2=torch.empty_like(lengths, dtype=torch.int64),
        c1_loc=torch.empty_like(lengths),
        c2_loc=torch.empty_like(lengths),
    )
    ctx = SimpleNamespace(bs=8, live_seq_lens=lengths, fm=fm, forward_batch=SimpleNamespace(out_cache_loc=loc))
    assert dsv41_decode.write_replay_rows(ctx, page_size=128)
    assert fm.start_pos.tolist() == [0, 0, 1, 2, 3, 4, 5, 7]
    assert fm.seqused.tolist() == [0, 1, 1, 1, 1, 1, 1, 1]
    assert fm.positions_cmp_padding_c1.tolist() == [0, 0, 1, 2, 0, 4, 5, 0]
    assert fm.c1_loc.tolist() == [-1, 129, 132, 131, -1, 135, 260, -1]
    assert fm.positions_cmp_padding_c2.tolist() == [0, 4, 0, 0, 0, 0, 0, 0]
    assert fm.c2_loc.tolist() == [66, 130, -1, -1, -1, -1, -1, -1]

    # Disabling Sinkhorn must bypass the replay kernel even if decode remains enabled.
    backend = DeepseekV4AscendAttnBackend.__new__(DeepseekV4AscendAttnBackend)
    backend._dsv4_has_low_ratio = True
    backend._dsv4_unique_compress_ratios = [0, 1, 2]
    backend.page_size = 128
    ctx.has_compress = False
    fm.c2_loc.fill_(-1)
    with (
        monkeypatch.context() as patch,
        envs.SGLANG_NPU_DSV41_FUSE_SINKHORN.override(False),
        envs.SGLANG_NPU_DSV41_FUSE_DECODE.override(True),
    ):
        patch.setattr(dsv41_decode, "write_replay_rows", lambda *_: pytest.fail("fused replay disabled"))
        backend._refresh_graph_decode_rows(ctx)
    assert fm.c2_loc.tolist() == [66, 130, -1, -1, -1, -1, -1, -1]

    # Reusing the captured buffers on an idle rank must clear both earlier writes.
    lengths.zero_()
    assert dsv41_decode.write_replay_rows(ctx, page_size=128)
    assert fm.c2_loc.tolist() == [-1] * 8
    assert fm.positions_cmp_padding_c2.tolist() == [0] * 8


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="Requires one Ascend 910C NPU")
@torch.inference_mode()
def test_deepseek_v41_decode_masks_nan_rows_before_inverse_rope() -> None:
    from sglang.srt.hardware_backend.npu.dsv4.dsv41_decode import mask_and_rotate

    # Alternating idle rows may contain stale NaNs. A negative quarter turn maps (2, 3) to (3, -2).
    x = torch.full((8, 8, 512), 7, dtype=torch.bfloat16)
    x[:, :, 448::2] = 2
    x[:, :, 449::2] = 3
    x[1::2] = float("nan")
    padding = torch.arange(8) % 2 != 0
    cos = torch.zeros(8, 1, 1, 64, dtype=x.dtype, device="npu")
    result = mask_and_rotate(x.npu(), padding.npu(), cos, torch.full_like(cos, -1))
    expected = torch.full_like(x, 7)
    expected[:, :, 448::2] = 3
    expected[:, :, 449::2] = -2
    expected[1::2] = 0
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
