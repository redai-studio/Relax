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
