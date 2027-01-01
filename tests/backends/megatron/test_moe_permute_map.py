# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA and Transformer Engine")
def test_expert_permutation_rows() -> None:
    """Check valid row IDs for a strided mask with empty tokens and a partial final tile."""
    from transformer_engine.pytorch.triton.permutation import make_row_id_map

    mask = torch.zeros((34, 67), device="cuda", dtype=torch.bool).T
    mask[::2, 0] = True
    mask[::3, 30:34] = True
    mask[32:34, :] = True
    mask[-1, 33] = True
    rows = make_row_id_map(mask, *mask.shape)

    # Expert-major enumeration assigns destination rows in permutation order.
    expert, token = mask.T.nonzero(as_tuple=True)
    destination = torch.arange(token.numel(), device=mask.device)
    order = (token * mask.size(1) - expert).argsort()
    slot = torch.arange(mask.size(1), device=mask.device) < mask.sum(1, keepdim=True)
    assert torch.equal(rows[:, -1], mask.sum(1))
    assert torch.equal(rows[:, :34][slot], destination[order])
    assert torch.equal(rows[:, 34:68][slot], expert[order])
