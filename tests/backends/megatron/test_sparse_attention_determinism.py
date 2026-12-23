# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Single-GPU regression tests for many queries sharing the same sparse KV
entries."""

from collections.abc import Callable, Iterator

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="Requires a Hopper or newer CUDA GPU for the sparse attention kernels",
)


@pytest.fixture
def cuda_rng() -> Iterator[torch.Generator]:
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(False)
        yield torch.Generator(device="cuda").manual_seed(23)
    finally:
        torch.set_deterministic_debug_mode(previous)


def _check_gradients(run: Callable[[], tuple[torch.Tensor, ...]], reference: tuple[torch.Tensor, ...]) -> None:
    # Warm up the atomic kernel before requesting the same shape in deterministic mode.
    atomic = run()
    torch.use_deterministic_algorithms(True)
    for default, first, second, expected in zip(atomic, run(), run(), reference, strict=True):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        for actual in (default, first):
            # BF16 attention uses the same relative L2 budget as the GLM sparse MLA tests.
            error = (actual.float() - expected).norm() / expected.norm()
            assert error < 0.02, f"Relative L2 error: {error.item()}"


def test_qsa_selected_id_gradients_repeat_with_shared_kv(cuda_rng: torch.Generator) -> None:
    from megatron.core.transformer.experimental_attention_variant.qsa_id_sparse import qsa_sparse_attention_id

    def tensor(heads: int) -> torch.Tensor:
        return torch.randn(2, heads, 512, 128, device="cuda", dtype=torch.bfloat16, generator=cuda_rng)

    inputs = tuple(tensor(h).requires_grad_() for h in (8, 2, 2))
    grad = tensor(8)
    pos = torch.arange(512, device="cuda", dtype=torch.int32).repeat(2, 1)
    blocks = torch.arange(32, device="cuda", dtype=torch.int32)
    ids = torch.where((pos[:, :, None] + 1) // 4 > blocks, blocks, -1)

    def run() -> tuple[torch.Tensor, ...]:
        out = qsa_sparse_attention_id(*inputs, ids, pos, ratio=4)
        return torch.autograd.grad(out, inputs, grad)

    # These IDs expose the first 32 complete blocks and the current incomplete block.
    q, k, v = (x.detach().float().requires_grad_() for x in inputs)
    i, j = pos[0, :, None], pos[0, None, :]
    allowed = (j <= i) & ((j < 32 * 4) | (j >= (i + 1) // 4 * 4))
    scores = (q @ k.repeat_interleave(4, dim=1).transpose(-1, -2)) * 128**-0.5
    expected = scores.masked_fill(~allowed, -torch.inf).softmax(-1) @ v.repeat_interleave(4, dim=1)
    _check_gradients(run, torch.autograd.grad(expected, (q, k, v), grad.float()))


def test_dsa_tilelang_gradients_across_head_blocks(cuda_rng: torch.Generator) -> None:
    from megatron.core.transformer.experimental_attention_variant.ops.sparse_mla import SparseMLA

    # 64 query heads share one KV head across two backward blocks.
    q = torch.randn(256, 64, 576, device="cuda", dtype=torch.bfloat16, generator=cuda_rng, requires_grad=True)
    kv = torch.randn(256, 1, 576, device="cuda", dtype=torch.bfloat16, generator=cuda_rng, requires_grad=True)
    grad = torch.randn(256, 64, 512, device="cuda", dtype=torch.bfloat16, generator=cuda_rng)
    rows = torch.arange(256, device="cuda", dtype=torch.int32)
    ids = torch.where(rows[:, None] >= rows[None, :], rows, -1)[:, None, :]

    def run() -> tuple[torch.Tensor, ...]:
        out, _ = SparseMLA.apply(q, kv, ids, 576**-0.5)
        return torch.autograd.grad(out, (q, kv), grad)

    ref_q, ref_kv = (x.detach().float().requires_grad_() for x in (q, kv))
    scores = (ref_q @ ref_kv[:, 0].T) * 576**-0.5
    causal = torch.ones(256, 256, dtype=torch.bool, device="cuda").tril()
    expected = scores.masked_fill(~causal[:, None, :], -torch.inf).softmax(-1) @ ref_kv[:, 0, :512]
    _check_gradients(run, torch.autograd.grad(expected, (ref_q, ref_kv), grad.float()))


def test_dsa_nope_replay_preserves_deterministic_gradients(cuda_rng: torch.Generator) -> None:
    from megatron.core.recompute import _with_attention_outputs
    from megatron.core.transformer.experimental_attention_variant.ops.tilelang_dsa import fused_sparse_mla_absorbed
    from torch.utils.checkpoint import checkpoint

    def tensor(heads: int) -> torch.Tensor:
        return torch.randn(256, 1, heads, 512, device="cuda", dtype=torch.bfloat16, generator=cuda_rng)

    q, kv = tensor(64).requires_grad_(), tensor(1).requires_grad_()
    grad = tensor(64)
    rows = torch.arange(256, device="cuda", dtype=torch.int32)
    ids = torch.where(rows[:, None] >= rows, rows, -1).unsqueeze(0)

    def attention(query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        return fused_sparse_mla_absorbed(query, key, ids, 512**-0.5, v_channels=512)

    torch.use_deterministic_algorithms(True)
    expected = torch.autograd.grad(attention(q, kv), (q, kv), grad)
    replay = _with_attention_outputs(attention, keep_mla=True)
    checkpoint(replay, q, kv, use_reentrant=True).backward(grad)
    torch.testing.assert_close((q.grad, kv.grad), expected, rtol=0, atol=0)


def test_dsa_tilelang_masked_padding_preserves_output_and_gradients(cuda_rng: torch.Generator) -> None:
    from megatron.core.transformer.experimental_attention_variant.ops.sparse_mla import SparseMLA

    def tensor(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=cuda_rng)

    torch.use_deterministic_algorithms(True)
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
