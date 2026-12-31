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


@pytest.mark.skipif(not hasattr(torch, "npu") or not torch.npu.is_available(), reason="Requires an Ascend NPU")
def test_fsdpturbo_swap_cache_managed_d2h_and_deferred_slab_lifecycle() -> None:
    mp.spawn(_check_managed_d2h_and_deferred_slab, nprocs=1)


def _check_managed_d2h_and_deferred_slab(rank: int) -> None:
    from fsdp_turbo.memory.swap.slab_arena import SlabArena
    from fsdp_turbo.memory.swap.swap_core import SwapCache, SwapHandle, SwapState
    from fsdp_turbo.utils.device import set_accelerator_compatible

    set_accelerator_compatible(torch.npu)
    torch.npu.set_device(rank)
    device = torch.device(f"npu:{rank}")

    # Track record_stream invocations on swap streams.
    recorded: list[tuple[int, object]] = []
    orig_record_stream = torch.Tensor.record_stream

    def _spy_record_stream(self, stream):
        recorded.append((self.data_ptr(), stream))
        return orig_record_stream(self, stream)

    torch.Tensor.record_stream = _spy_record_stream
    try:
        # 1) Standalone SwapHandle (unmanaged lifetime) must still call record_stream(d2h_stream).
        standalone_arena = SlabArena(slab_size_bytes=8 * 1024 * 1024, pin_memory=True, pool_policy="standard")
        swap_stream = torch.npu.Stream()
        standalone_src = torch.ones(1024, dtype=torch.bfloat16, device=device)
        standalone_ptr = standalone_src.data_ptr()
        standalone_handle = SwapHandle(
            standalone_src, h2d_stream=swap_stream, d2h_stream=swap_stream, cpu_arena=standalone_arena
        )
        standalone_handle.swap_out()
        assert any(ptr == standalone_ptr and s is swap_stream for ptr, s in recorded)
        standalone_handle.clear()
        standalone_arena.release_empty_slabs()

        # 2) SwapCache-managed D2H must skip record_stream(_d2h_stream) and defer H2D waits on pooled slabs.
        recorded.clear()
        arena = SlabArena(slab_size_bytes=64 * 1024 * 1024, pin_memory=True, pool_policy="standard")
        cache = SwapCache(
            capacity_bytes=8 * 1024 * 1024,
            soft_limit_bytes=0,
            cpu_arena=arena,
            enable_prefetch=True,
        )
        numel = (4 * 1024 * 1024) // 2  # 4 MiB bf16 per tensor (4 tensors = 16 MiB > 8 MiB budget)
        h2d_sync_calls = 0

        class _CountingEvent:
            def __init__(self, inner):
                self._inner = inner

            def record(self, *a, **kw):
                return self._inner.record(*a, **kw)

            def wait(self, *a, **kw):
                return self._inner.wait(*a, **kw)

            def query(self):
                return self._inner.query()

            def synchronize(self):
                nonlocal h2d_sync_calls
                h2d_sync_calls += 1
                return self._inner.synchronize()

            def __getattr__(self, name):
                return getattr(self._inner, name)

        for iteration in range(2):
            handles = []
            refs = []
            for idx in range(4):
                src = torch.full(
                    (numel,), float((iteration + 1) * 10 + idx) * 0.125, dtype=torch.bfloat16, device=device
                )
                refs.append(src.clone())
                h = cache.put(src)
                h._h2d_event = _CountingEvent(h._h2d_event)
                handles.append(h)
                del src

            # Managed D2H path must never record_stream onto cache._d2h_stream.
            assert not any(s is cache._d2h_stream for _, s in recorded)

            # Force D2H completion and verify eager reaping releases completed source tensors.
            cache._d2h_stream.synchronize()
            cache._reap_completed_d2h()
            assert all(h.state() is SwapState.DDR_ONLY for h in handles)
            assert cache.hbm_bytes == 0

            h2d_sync_calls = 0
            for h, ref in reversed(list(zip(handles, refs))):
                out = cache.pop(h)
                assert int((out.view(torch.int16) != ref.view(torch.int16)).sum().item()) == 0
                del out, ref

            # Pooled slab must defer H2D waits off the per-unpack path.
            assert h2d_sync_calls == 0
            if iteration == 1:
                assert cache._iter_stats["prefetch_issued"] >= 2

            cache.clear()

        # 3) Early pop() while D2H_IN_PROGRESS detaches without host sync or record_stream,
        # retains the source tensor in _d2h_detached until its event completes, and syncs on clear().
        recorded.clear()
        d2h_sync_calls = 0

        class _GatedEvent:
            def __init__(self, inner):
                self._inner = inner
                self.hold_pending = True

            def record(self, *a, **kw):
                return self._inner.record(*a, **kw)

            def wait(self, *a, **kw):
                return self._inner.wait(*a, **kw)

            def query(self):
                return False if self.hold_pending else self._inner.query()

            def synchronize(self):
                nonlocal d2h_sync_calls
                d2h_sync_calls += 1
                self.hold_pending = False
                return self._inner.synchronize()

            def __getattr__(self, name):
                return getattr(self._inner, name)

        early_src = torch.full((numel,), 3.5, dtype=torch.bfloat16, device=device)
        early_ref = early_src.clone()
        orig_event_cls = torch.accelerator.Event

        def _make_gated_event():
            return _GatedEvent(orig_event_cls())

        torch.accelerator.Event = _make_gated_event
        try:
            early_h = cache.put(early_src)
        finally:
            torch.accelerator.Event = orig_event_cls
        del early_src
        early_h._put_event.hold_pending = False
        early_h._h2d_event.hold_pending = False
        assert early_h.state() is SwapState.D2H_IN_PROGRESS

        early_out = cache.pop(early_h)
        assert d2h_sync_calls == 0
        assert not any(s is cache._d2h_stream for _, s in recorded)
        assert len(cache._d2h_detached) == 1
        assert int((early_out.view(torch.int16) != early_ref.view(torch.int16)).sum().item()) == 0
        del early_out, early_ref

        # Reaping after real DMA finishes releases the detached tensor with zero host sync.
        cache._d2h_stream.synchronize()
        early_h._d2h_event.hold_pending = False
        cache._reap_completed_d2h()
        assert not cache._d2h_detached
        assert d2h_sync_calls == 0

        # Also verify cache.clear() synchronizes any still-pending detached entry before dropping it.
        clear_src = torch.full((numel,), 4.5, dtype=torch.bfloat16, device=device)
        torch.accelerator.Event = _make_gated_event
        try:
            clear_h = cache.put(clear_src)
        finally:
            torch.accelerator.Event = orig_event_cls
        del clear_src
        clear_h._put_event.hold_pending = False
        clear_h._h2d_event.hold_pending = False
        assert clear_h.state() is SwapState.D2H_IN_PROGRESS
        clear_out = cache.pop(clear_h)
        del clear_out
        assert len(cache._d2h_detached) == 1
        cache.clear()
        assert not cache._d2h_detached
        assert d2h_sync_calls == 1

        torch.npu.synchronize()
        cache.release_empty_slabs()
    finally:
        torch.Tensor.record_stream = orig_record_stream
