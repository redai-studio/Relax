# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""910C regression tests for FSDPTurbo SwapCache unpinned and pinned paths."""

import pytest
import torch
import torch.multiprocessing as mp


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="Requires an Ascend NPU")
@pytest.mark.parametrize("pin_memory", [False, True], ids=["unpinned", "pinned"])
def test_fsdpturbo_swap_cache_evict_restore_bit_exact(pin_memory: bool) -> None:
    # Isolate FSDPTurbo's process-wide torch.accelerator compatibility patch.
    mp.spawn(_check_swap_cache_roundtrip, args=(pin_memory,), nprocs=1)


def _check_swap_cache_roundtrip(rank: int, pin_memory: bool) -> None:
    from fsdp_turbo.memory.swap.slab_arena import SlabArena, SlabBuffer
    from fsdp_turbo.memory.swap.swap_core import SwapCache
    from fsdp_turbo.utils.device import set_accelerator_compatible

    set_accelerator_compatible(torch.npu)
    torch.npu.set_device(rank)

    # Verify SlabArena exposes the public pin_memory attribute expected by SwapHandle.
    arena = SlabArena(slab_size_bytes=8 * 1024 * 1024, pin_memory=pin_memory, pool_policy="none")
    assert arena.pin_memory is pin_memory

    if not pin_memory:
        # Unpinned SlabBuffer must pre-fault every OS page at creation.
        probe_slab = SlabBuffer(2 * 1024 * 1024, device="cpu", pin_memory=False)
        assert int(probe_slab.buf[0].item()) == 0
        assert int(probe_slab.buf[-1].item()) == 0
        del probe_slab

    # capacity_bytes=0 forces immediate D2H offload on put() and H2D restore on pop().
    cache = SwapCache(cpu_arena=arena, capacity_bytes=0, enable_prefetch=False)
    compute_stream = torch.npu.Stream()
    consumer2_stream = torch.npu.Stream()
    numel = (4 * 1024 * 1024) // 2  # 4 MiB bf16 tensor spanning multiple 4 KB / 2 MiB boundaries

    for step in range(4):
        with torch.npu.stream(compute_stream):
            base = float((step + 1) * 0.25)
            src = torch.full((numel,), base, dtype=torch.bfloat16, device=f"npu:{rank}")
            idx = torch.arange(0, numel, 2048, device=f"npu:{rank}")
            src[idx] = ((idx % 97).to(torch.bfloat16) * 0.0625 + base).to(torch.bfloat16)
            ref = src.clone()

            handle = cache.put(src)
            del src
            assert handle._d2h_inline is (not pin_memory)
            assert cache.hbm_bytes == 0
            assert cache.ddr_bytes > 0

            # Overwrite freed HBM pool memory to surface any premature-release race.
            scratch = torch.empty((numel,), dtype=torch.bfloat16, device=f"npu:{rank}").fill_(-7.0)
            del scratch

            restored = cache.pop(handle)
            assert handle._h2d_inline is (not pin_memory)
            assert int((restored.view(torch.int16) != ref.view(torch.int16)).sum().item()) == 0
            del restored, ref

            # Exercise put_shared / restore_shared across two consumer streams.
            shared_src = torch.full((numel // 4,), base + 0.5, dtype=torch.bfloat16, device=f"npu:{rank}")
            shared_ref = shared_src.clone()
            shared_handle = cache.put_shared(shared_src)
            del shared_src
            s1 = cache.restore_shared(shared_handle)
            assert int((s1.view(torch.int16) != shared_ref.view(torch.int16)).sum().item()) == 0

        consumer2_stream.wait_stream(compute_stream)
        with torch.npu.stream(consumer2_stream):
            s2 = cache.restore_shared(shared_handle)
            assert int((s2.view(torch.int16) != shared_ref.view(torch.int16)).sum().item()) == 0

        compute_stream.synchronize()
        consumer2_stream.synchronize()
        del s1, s2, shared_ref, shared_handle
        cache.clear()
        assert cache.hbm_bytes == 0
        assert cache.ddr_bytes == 0
