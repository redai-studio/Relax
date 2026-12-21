# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exercise cpu_tensor backup with a partial QSA group and recycled
allocations."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from packaging.version import Version


sglang = pytest.importorskip("sglang")
if Version(sglang.__version__) < Version("1.0.0"):
    pytest.skip("Requires SGLang v1", allow_module_level=True)
else:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache import common
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

RATIO = 4
PAGE = 128
WIDTH = 128
NUM_PAGES = 18
LENGTH = 16 * PAGE + 6


class _Rows:
    def __init__(self, tensor):
        self.data = tensor

    def get_cpu_copy(self, indices, **kwargs):
        return self.data[indices].cpu().clone()

    def load_cpu_copy(self, copy, indices, **kwargs):
        self.data[indices] = copy.to(self.data.device)


def _pool(device, dtype):
    pool = QSATokenToKVPool.__new__(QSATokenToKVPool)
    pool.qsa_num_request_slots = 5
    pool.qsa_compress_ratio = RATIO
    pool.full_attention_layer_id_mapping = {0: 0, 2: 1}
    pool.layer_transfer_counter = None
    pool._mamba_translate = lambda ids: ids
    capacity = (2 * NUM_PAGES + 1) * PAGE
    ring = pool.qsa_num_request_slots * RATIO

    def random(*shape):
        return torch.randn(*shape, device=device, dtype=torch.bfloat16)

    pool.full_kv_pool = _Rows(random(capacity, 2, WIDTH))
    pool.mamba_pool = _Rows(random(6, 16))
    pool.qsa_key_state_buffer_pool = [random(ring, 1, WIDTH) for _ in range(2)]
    pool.qsa_rope_position_buffer = torch.arange(ring * 3, device=device).view(ring, 3)
    pool.qsa_compressed_k_buffer_pool = [random(capacity // RATIO, 1, WIDTH).to(dtype) for _ in range(2)]
    return pool


def _snapshot(pool, row, state, tokens):
    # Independent addresses in request order. Never use the implementation's
    # own slot selectors to compute the expected values.
    ring = slice(row * RATIO, (row + 1) * RATIO)
    slots = (tokens[:LENGTH:RATIO] // RATIO).long()
    return [
        pool.full_kv_pool.data[tokens[:LENGTH]],
        pool.mamba_pool.data[state].clone(),
        *(buf.index_select(0, slots).view(torch.uint8) for buf in pool.qsa_compressed_k_buffer_pool),
        *(buf[ring].clone() for buf in pool.qsa_key_state_buffer_pool),
        pool.qsa_rope_position_buffer[ring].clone(),
    ]


def _exercise(device, dtype):
    torch.manual_seed(244)
    pool = _pool(device, dtype)
    alloc = PagedTokenToKVPoolAllocator.__new__(PagedTokenToKVPoolAllocator)
    alloc._kvcache = pool
    alloc.state = None
    ids = torch.arange(1, NUM_PAGES + 1, device=device, dtype=torch.int32)
    old_pages = ids.flip(0)
    new_pages = ids.roll(3) + NUM_PAGES

    def positions(pages):
        return (pages[:, None] * PAGE + torch.arange(PAGE, device=device)).flatten()

    old, new = positions(old_pages), positions(new_pages)
    table = torch.zeros(5, old.numel(), device=device, dtype=torch.int32)
    table[1], table[3] = old, new
    rows = SimpleNamespace(req_to_token=table)
    req = Req.__new__(Req)
    req.origin_input_ids, req.output_ids = [0] * LENGTH, [1]
    req.kv = SimpleNamespace(req_pool_idx=1, mamba_pool_idx=torch.tensor([2], device=device), retraction_backup=None)
    expected = _snapshot(pool, 1, 2, old)
    assert LENGTH % RATIO == 2
    with patch.object(common, "get_resources", return_value=SimpleNamespace(experts_capturer=None)):
        assert common.backup_kv_cache(req, None, rows, alloc, "cpu_tensor")

    # Reuse all old slots, including the tail's incomplete compression group.
    for buf in pool.qsa_key_state_buffer_pool:
        buf[RATIO : 2 * RATIO].fill_(9)
    for buf in pool.qsa_compressed_k_buffer_pool:
        buf.view(torch.uint8)[old[::RATIO] // RATIO] = 0
    pool.qsa_rope_position_buffer[RATIO : 2 * RATIO].zero_()
    pool.full_kv_pool.data[old] = 0
    pool.mamba_pool.data[2] = 0
    other = _snapshot(pool, 1, 2, old)
    req.kv.req_pool_idx = 3
    req.kv.mamba_pool_idx = torch.tensor([4], device=device)
    common.restore_kv_cache(req, None, rows, alloc, "cpu_tensor")
    assert req.kv.retraction_backup is None
    for i, (actual, reference) in enumerate(zip(_snapshot(pool, 3, 4, new), expected, strict=True)):
        assert torch.equal(actual, reference), i
    for actual, reference in zip(_snapshot(pool, 1, 2, old), other, strict=True):
        assert torch.equal(actual, reference)
    return pool, old_pages, new_pages, expected


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_partial_group_retraction(dtype):
    with patch("sglang.srt.platforms.current_platform.synchronize"):
        _exercise("cpu", dtype)
