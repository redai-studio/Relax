# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import pytest
import torch

from relax.backends.sglang.delta_weight_sync import nan_mask


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.cuda is None, reason="requires CUDA")
@pytest.mark.parametrize("destination_gap", [0, 4])
def test_native_cuda_mask_copies_tp_column_slices(destination_gap):
    from relax.backends.sglang.delta_weight_sync.masked_copy_kernel import copy_present, warmup_copy_present

    words = torch.tensor([0, -32768, 1, -32767, 0x7F80, -128, 0x7F81, -125], dtype=torch.int16)
    source = words.repeat(155)[: 65 * 19].reshape(65, 19).cuda().view(torch.bfloat16)[:, 1:10]
    original = torch.full((65, 9 + destination_gap), 0x7FC5, dtype=torch.int16)
    backing = original.cuda()
    destination = backing.view(torch.bfloat16)[:, destination_gap : destination_gap + 9]
    expected = original.clone()
    expected[:, destination_gap : destination_gap + 9] = torch.where(
        torch.isnan(source.cpu()), destination.cpu().view(torch.int16), source.cpu().view(torch.int16)
    )
    version = destination._version
    warmup_copy_present(backing.view(torch.bfloat16))
    assert destination._version == version
    assert torch.equal(backing.cpu(), original)
    assert copy_present(destination, source)
    assert destination._version == version + 1
    assert torch.equal(backing.cpu(), expected)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.cuda is None, reason="requires CUDA")
@pytest.mark.parametrize("source_offset", [0, 1])
@pytest.mark.parametrize(
    ("dtype", "word", "infinity", "sign"),
    [
        (torch.float16, torch.int16, 0x7C00, -(1 << 15)),
        (torch.bfloat16, torch.int16, 0x7F80, -(1 << 15)),
        (torch.float32, torch.int32, 0x7F800000, -(1 << 31)),
    ],
)
def test_native_cuda_mask_writes_only_present_words(dtype, word, infinity, sign, source_offset):
    from relax.backends.sglang.delta_weight_sync.masked_copy_kernel import copy_present, warmup_copy_present

    # Include both signs of zero, subnormals, infinities and NaNs with different payloads.
    words = torch.tensor(
        [0, sign, 1, sign + 1, infinity, sign + infinity, infinity + 1, sign + infinity + 3], dtype=word
    )
    source = words.repeat(65).cuda()[source_offset : source_offset + 513].view(dtype)
    original = torch.full((515,), infinity + 7, dtype=word)
    model = torch.nn.Module()
    model.register_buffer("weight", original.cuda().view(dtype))
    expected = original.clone()
    present = (torch.arange(source.numel()) + source_offset) % len(words) < 6
    expected[source_offset : source_offset + 513][present] = words.repeat(65)[source_offset : source_offset + 513][
        present
    ]

    destination = model.weight[source_offset : source_offset + 513]
    version = destination._version
    warmup_copy_present(model.weight)
    assert destination._version == version
    assert torch.equal(model.weight.view(word).cpu(), original)
    assert copy_present(destination, source)
    assert destination._version == version + 1
    assert torch.equal(model.weight.view(word).cpu(), expected)

    # Overlap needs a snapshot of the source before any destination words change.
    assert not copy_present(model.weight[1:], model.weight[:-1])
    expected[1:] = torch.where(torch.isnan(expected[:-1].view(dtype)), expected[1:], expected[:-1])
    with nan_mask._masked_copy(model):
        model.weight[1:].copy_(model.weight[:-1])
    assert torch.equal(model.weight.view(word).cpu(), expected)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.cuda is None, reason="requires CUDA")
def test_cuda_virtual_zero_and_forward_ad_use_native_copy():
    model = torch.nn.Module()
    model.register_buffer("weight", torch.ones(3, device="cuda"))
    zeros = torch._efficientzerotensor((3,), dtype=torch.float32, device="cuda")
    with nan_mask._masked_copy(model):
        model.weight.copy_(zeros)
    assert torch.equal(model.weight.cpu(), torch.zeros(3))

    with torch.no_grad(), torch.autograd.forward_ad.dual_level(), nan_mask._masked_copy(model):
        values = torch.tensor([3.0, float("nan"), -0.0], device="cuda")
        dual = torch.autograd.forward_ad.make_dual(values, torch.ones_like(values))
        model.weight.copy_(dual)
        primal, tangent = torch.autograd.forward_ad.unpack_dual(model.weight)
        assert torch.equal(primal.cpu().view(torch.int32), torch.tensor([3.0, 0.0, -0.0]).view(torch.int32))
        assert torch.equal(tangent.cpu(), torch.tensor([1.0, 0.0, 1.0]))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.cuda is None, reason="requires CUDA")
def test_sparse_cuda_to_pinned_native_weight_transfers_only_present_words(monkeypatch):
    from relax.backends.sglang.delta_weight_sync import host_masked_copy as host

    model = torch.nn.Module()
    old = torch.full((10, 8), 0x7FC5, dtype=torch.int16)
    model.register_buffer("weight", old.pin_memory().view(torch.bfloat16))
    source = torch.full((4, 4), float("nan"), dtype=torch.bfloat16, device="cuda")
    source[0, 0], source[3, 3] = -0.0, float("inf")
    expected = old.clone()
    expected[1, 0], expected[4, 6] = -32768, 0x7F80
    transfers = []
    download = host._download

    def record(indices, values):
        transfers.append((indices.nbytes, values.nbytes))
        positions, words = download(indices, values)
        assert positions.is_pinned() and words.is_pinned()
        return positions, words

    monkeypatch.setattr(host, "_download", record)
    monkeypatch.setattr(host, "_TILE_ELEMENTS", 5)
    with nan_mask._masked_copy(model):
        model.weight[1:5, ::2].copy_(source)
    assert torch.equal(model.weight.view(torch.int16), expected)
    assert transfers == [(4, 2), (4, 2)]
