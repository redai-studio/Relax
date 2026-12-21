# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Single-GPU regression tests for many queries sharing the same sparse KV
entries."""

from collections.abc import Iterator

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="Requires a Hopper or newer CUDA GPU for the sparse attention kernels",
)


@pytest.fixture
def deterministic() -> Iterator[torch.Generator]:
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        yield torch.Generator(device="cuda").manual_seed(23)
    finally:
        torch.set_deterministic_debug_mode(previous)


def test_qsa_selected_id_gradients_repeat_with_shared_kv(deterministic: torch.Generator) -> None:
    from megatron.core.transformer.experimental_attention_variant.qsa_id_sparse import qsa_sparse_attention_id

    def tensor(heads: int) -> torch.Tensor:
        return torch.randn(2, heads, 512, 128, device="cuda", dtype=torch.bfloat16, generator=deterministic)

    inputs = tuple(tensor(h).requires_grad_() for h in (8, 2, 2))
    grad = tensor(8)
    pos = torch.arange(512, device="cuda", dtype=torch.int32).repeat(2, 1)
    blocks = torch.arange(32, device="cuda", dtype=torch.int32)
    ids = torch.where((pos[:, :, None] + 1) // 4 > blocks, blocks, -1)

    def run() -> tuple[torch.Tensor, ...]:
        out = qsa_sparse_attention_id(*inputs, ids, pos, ratio=4)
        return torch.autograd.grad(out, inputs, grad)

    for first, second in zip(run(), run(), strict=True):
        assert first.isfinite().all() and first.count_nonzero()
        torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_dsa_tilelang_masked_padding_preserves_output_and_gradients(deterministic: torch.Generator) -> None:
    from megatron.core.transformer.experimental_attention_variant.ops.sparse_mla import SparseMLA

    def tensor(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=deterministic)

    q = tensor(1, 256, 16, 576).requires_grad_()
    kv = tensor(1, 256, 1, 576).requires_grad_()
    grad = tensor(1, 256, 16, 512)
    rows = torch.arange(256, device="cuda", dtype=torch.int32)
    ids = torch.where(rows[:, None] >= rows[None, :192], rows[:192], -1).view(1, 256, 1, 192)

    def run(indices: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out, _ = SparseMLA.apply(q, kv, indices, 576**-0.5)
        return out, *torch.autograd.grad(out, (q, kv), grad)

    # A completely masked fourth tile cannot change the first three tiles.
    padded = torch.nn.functional.pad(ids, (0, 64), value=-1)
    for first, second in zip(run(ids), run(padded), strict=True):
        assert first.isfinite().all() and first.count_nonzero()
        torch.testing.assert_close(first, second, rtol=0, atol=0)
