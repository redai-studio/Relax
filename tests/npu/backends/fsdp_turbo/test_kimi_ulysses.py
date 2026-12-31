# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Four Gloo ranks exercise the FSDPTurbo runtime provided by the NPU image."""

from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F

from relax.backends.fsdp_turbo import model_utils as mu
from tests.cpu.backends.fsdp_turbo.test_kimi_k31 import _image_batch, _ImageModel, _run_distributed


def _check_cp_loss(rank, _root):
    from fsdp_turbo.distributed.context_parallel.kv_allgather.utils import kv_allgather

    group = dist.group.WORLD
    torch.manual_seed(22)
    model = _ImageModel(torch.randn(1, 13, 3), vocab=7, expected_ids=[0, 9, 1, 2, 3, 4, 5, 6, 1, 2, 3, 1])
    data = _image_batch([0, 9, 9, 1, 2, 3, 4, 5, 6, 1, 2, 3, 1], [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1])
    # The first prediction crosses the CP rank boundary. Ranks 1 and 3 have no targets.
    ref = F.cross_entropy(model.language_model.lm_head(model.hidden[0, [3, 10, 11]]), torch.tensor([2, 3, 1]))
    expected = torch.autograd.grad(ref, tuple(model.parameters()))
    mu._ulysses_cp_context = lambda: (group, rank, 4)
    actual, _ = mu.sft_microbatch_loss(
        model, data, [0], torch.device("cpu"), 1, per_token_loss=True, step_token_count=3
    )
    torch.testing.assert_close(actual, ref)
    actual.backward()
    for p, g in zip(model.parameters(), expected, strict=True):
        dist.all_reduce(p.grad, group=group)
        torch.testing.assert_close(p.grad / 4, g)
    v = torch.arange(12.0).reshape(4, 3).requires_grad_()
    full = kv_allgather(v, group, gather_dim=0)
    full[: (rank + 1) * 4].sum().backward()
    torch.testing.assert_close(v.grad, torch.full_like(v, 4 - rank))


def test_kimi_ulysses_sft_matches_full_sequence(tmp_path: Path) -> None:
    _run_distributed(tmp_path, _check_cp_loss)
