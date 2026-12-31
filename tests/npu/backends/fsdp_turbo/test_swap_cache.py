# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""910C regression tests for FSDPTurbo SwapCache unpinned and pinned paths."""

import gc
import weakref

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
def test_fsdpturbo_swap_cache_managed_d2h_lifecycle() -> None:
    mp.spawn(_check_managed_d2h_lifecycle, nprocs=1)


def _check_managed_d2h_lifecycle(rank: int) -> None:
    from fsdp_turbo.memory.swap.slab_arena import SlabArena
    from fsdp_turbo.memory.swap.swap_core import SwapCache, SwapHandle, SwapState
    from fsdp_turbo.utils.device import set_accelerator_compatible

    set_accelerator_compatible(torch.npu)
    torch.npu.set_device(rank)
    device = torch.device(f"npu:{rank}")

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

        # 2) SwapCache-managed D2H skips record_stream(_d2h_stream), retains source tensors until
        # their own _d2h_event completes, and waits only the earliest uncompleted copy on overflow.
        recorded.clear()

        class _GatedEvent:
            def __init__(self, inner):
                self._inner = inner
                self.hold_pending = True
                self.sync_calls = 0

            def record(self, *a, **kw):
                return self._inner.record(*a, **kw)

            def wait(self, *a, **kw):
                return self._inner.wait(*a, **kw)

            def query(self):
                return False if self.hold_pending else self._inner.query()

            def synchronize(self):
                self.sync_calls += 1
                self.hold_pending = False
                return self._inner.synchronize()

            def __getattr__(self, name):
                return getattr(self._inner, name)

        orig_event_cls = torch.accelerator.Event

        def _put_gated(cache_obj, tensor):
            torch.accelerator.Event = lambda: _GatedEvent(orig_event_cls())
            try:
                handle = cache_obj.put(tensor)
            finally:
                torch.accelerator.Event = orig_event_cls
            handle._put_event.hold_pending = False
            handle._h2d_event.hold_pending = False
            return handle

        arena = SlabArena(slab_size_bytes=64 * 1024 * 1024, pin_memory=True, pool_policy="standard")
        cache = SwapCache(
            capacity_bytes=8 * 1024 * 1024,
            soft_limit_bytes=0,
            cpu_arena=arena,
            enable_prefetch=True,
        )
        numel = (4 * 1024 * 1024) // 2  # 4 MiB bf16 per tensor (2 tensors = 8 MiB budget)

        t0 = torch.full((numel,), 1.25, dtype=torch.bfloat16, device=device)
        t1 = torch.full((numel,), 2.25, dtype=torch.bfloat16, device=device)
        ref0, ref1 = t0.clone(), t1.clone()
        w0, w1 = weakref.ref(t0), weakref.ref(t1)
        h0 = _put_gated(cache, t0)
        h1 = _put_gated(cache, t1)
        del t0, t1
        gc.collect()

        assert not any(s is cache._d2h_stream for _, s in recorded)
        assert h0.state() is SwapState.D2H_IN_PROGRESS
        assert h1.state() is SwapState.D2H_IN_PROGRESS
        assert w0() is not None
        assert w1() is not None
        assert h0._d2h_event.sync_calls == 0
        assert h1._d2h_event.sync_calls == 0

        # Putting a 3rd tensor exceeds 8 MiB budget: must synchronize ONLY h0 (earliest) and release t0.
        t2 = torch.full((numel,), 3.25, dtype=torch.bfloat16, device=device)
        ref2 = t2.clone()
        w2 = weakref.ref(t2)
        h2 = _put_gated(cache, t2)
        del t2
        gc.collect()

        assert h0._d2h_event.sync_calls == 1
        assert h1._d2h_event.sync_calls == 0
        assert h2._d2h_event.sync_calls == 0
        assert h0.state() is SwapState.DDR_ONLY
        assert w0() is None
        assert h1.state() is SwapState.D2H_IN_PROGRESS
        assert h2.state() is SwapState.D2H_IN_PROGRESS
        assert w1() is not None
        assert w2() is not None

        # Reaping after h1 finishes releases t1 without host sync while h2 remains alive.
        cache._d2h_stream.synchronize()
        h1._d2h_event.hold_pending = False
        cache._reap_completed_d2h()
        gc.collect()
        assert h1._d2h_event.sync_calls == 0
        assert h1.state() is SwapState.DDR_ONLY
        assert w1() is None
        assert h2.state() is SwapState.D2H_IN_PROGRESS
        assert w2() is not None

        # 3) Early pop() on h2 while D2H_IN_PROGRESS: keeps source tensor and CPU buffer alive until
        # _d2h_event finishes without host sync or record_stream, then reclaims both on reap/clear.
        out2 = cache.pop(h2)
        assert h2._d2h_event.sync_calls == 0
        assert not any(s is cache._d2h_stream for _, s in recorded)
        assert len(cache._d2h_detached) == 1
        assert int((out2.view(torch.int16) != ref2.view(torch.int16)).sum().item()) == 0
        del out2, ref2
        gc.collect()
        # Source tensor must remain alive before copy completes.
        assert w2() is not None

        h2._d2h_event.hold_pending = False
        cache._reap_completed_d2h()
        gc.collect()
        assert not cache._d2h_detached
        assert w2() is None
        assert h2._d2h_event.sync_calls == 0

        # Verify restored DDR tensors are bit-exact as well.
        out1 = cache.pop(h1)
        out0 = cache.pop(h0)
        assert int((out1.view(torch.int16) != ref1.view(torch.int16)).sum().item()) == 0
        assert int((out0.view(torch.int16) != ref0.view(torch.int16)).sum().item()) == 0
        del out0, out1, ref0, ref1
        cache.clear()
        assert arena.stats()["active_slabs"] == 0

        # Also verify cache.clear() synchronizes and reclaims any still-pending detached entry.
        clear_src = torch.full((numel,), 4.5, dtype=torch.bfloat16, device=device)
        clear_ref = clear_src.clone()
        w_clear = weakref.ref(clear_src)
        clear_h = _put_gated(cache, clear_src)
        del clear_src
        clear_out = cache.pop(clear_h)
        assert clear_h._d2h_event.sync_calls == 0
        assert int((clear_out.view(torch.int16) != clear_ref.view(torch.int16)).sum().item()) == 0
        del clear_out, clear_ref
        gc.collect()
        assert len(cache._d2h_detached) == 1
        assert w_clear() is not None
        assert arena.stats()["active_slabs"] == 1

        cache.clear()
        gc.collect()
        assert not cache._d2h_detached
        assert w_clear() is None
        assert arena.stats()["active_slabs"] == 0
        assert clear_h._d2h_event.sync_calls == 1

        torch.npu.synchronize()
        cache.release_empty_slabs()
    finally:
        torch.Tensor.record_stream = orig_record_stream
