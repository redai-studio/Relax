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
