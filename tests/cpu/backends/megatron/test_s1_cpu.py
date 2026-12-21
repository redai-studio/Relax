# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from dataclasses import replace
from itertools import pairwise

import pytest
import torch

from relax.backends.megatron.s1_policy import Cost, Policy, combine, probe_filter, probe_segments
from relax.backends.megatron.s1_pool import Lease, Pool


M = 1 << 20
Q = Cost("QSA", 5 * M, 10, 25, 10, 2, 6, 7)
G = Cost("GDN", 3 * M, 10, 25, 3, 1, 3, 3)
E = Cost("MoE", 5 * M, 10, 25, 4, 2, 4, 5)
SKIP = replace(E, kind="skip", size=0)


def test_filter_uses_size_not_module_identity():
    kinds = ["QSA", "MoE", "GDN", "MoE", "skip"]
    sizes = [20 * M + 1, 20 * M, 18 * M, 0, M]
    assert probe_filter(kinds, sizes, 44 * M) == ["skip", "MoE", "GDN", "skip", "skip"]
    assert probe_filter(kinds, sizes, 48 * M) == ["QSA", "MoE", "GDN", "skip", "skip"]
    assert probe_filter(kinds, sizes, 8 * M) == ["skip"] * len(kinds)


def test_probe_excludes_oversized_or_unmeasured_peer(monkeypatch):
    from types import SimpleNamespace

    from relax.backends.megatron import s1_runtime

    local = SimpleNamespace(
        step=0,
        micro=7,
        pool=SimpleNamespace(capacity=44 * M),
        replay_bytes=[10 * M, 10 * M, 10 * M],
        probe_kinds=["QSA", "MoE", "GDN"],
    )
    monkeypatch.setattr(s1_runtime, "_gather", lambda row: [row, [21 * M, 0, 20 * M]])
    s1_runtime.Adaptive.advance(local, 1)
    assert local.probe_kinds == ["skip", "skip", "GDN"]
    assert local.replay_bytes == [21 * M, 0, 20 * M]


def test_calibration_spreads_saves_and_skips_unmeasured_tail():
    kinds = (["GDN", "MoE"] * 3 + ["QSA", "MoE"]) * 10
    assert not probe_segments(kinds, 0, 0, 0)
    groups = [probe_segments(kinds, 8, step, micro) for step in (1, 2) for micro in range(8)]
    assert sorted(i for group in groups[:-1] for i in group) == list(range(78))
    assert groups[0] == groups[-1]
    assert {kinds[i] for i in groups[0]} == {"QSA", "GDN", "MoE"}
    assert max(map(len, groups)) == 6
    assert max(sum(kinds[i] == "MoE" for i in group) for group in groups) == 3
    for count in (1, 2, 4, 8, 12):
        for step in (1, 2):
            for micro in range(count):
                layers = sorted(i // 2 for i in probe_segments(kinds, count, step, micro))
                assert all(b - a >= 3 for a, b in pairwise(layers))


def test_replay_size_deduplicates_views_without_allocator_or_cuda():
    from types import SimpleNamespace

    from relax.backends.megatron.checkpoint_saved_tensors import _ALIGNMENT, _Group, _Saved

    group = _Group(SimpleNamespace(is_discarded=lambda t: False))
    x = torch.arange(128, dtype=torch.float32)
    for i, t in enumerate((x, x.view(4, 32), x.clone())):
        saved = _Saved(t)
        saved.span = t.numel()
        group.pending[t.untyped_storage()._cdata, 0, i] = saved
    group.excluded.add(t.untyped_storage()._cdata)
    assert group.flush(measure_only=True) == x.nbytes + 2 * _ALIGNMENT
    assert not group.pending and not group.slabs
    assert group.flush(measure_only=True) == 0


def test_reprobe_charges_warm_save_even_when_slower():
    from types import SimpleNamespace

    from relax.backends.megatron.s1_runtime import Adaptive

    state = SimpleNamespace(kinds=["QSA", "MoE"], sizes=[1024, 2048])
    timings = {(0, "forward"): [10.0], (1, "forward"): [5.0], (0, "save"): [65.0, 16.0], (1, "save"): [16.0, 30.0]}
    assert [c.pack for c in Adaptive.costs(state, timings)] == [1.0, 15.0]


def test_composite_attention_keeps_timing_and_sibling_moe():
    from types import SimpleNamespace

    from relax.backends.megatron.s1_runtime import Adaptive

    class GatedDeltaNet:
        pass

    class QwenSparseSelfAttention:
        pass

    layers = [
        SimpleNamespace(
            self_attention=attn,
            mlp=SimpleNamespace(router=object()),
            _forward_attention=lambda x: x,
            _forward_mlp=lambda x: x,
        )
        for attn in (GatedDeltaNet(), QwenSparseSelfAttention(), GatedDeltaNet())
    ]
    layers[0].per_layer_embedding = object()
    state = Adaptive(SimpleNamespace(device=torch.device("cpu")), layers, 8 * M)
    assert state.kinds[:2] == ["GDN", "MoE"]
    measured = set().union(*(probe_segments(state.probe_kinds, 8, 1, micro) for micro in range(8)))
    assert measured == {1, 2, 3}


def test_rank_bottleneck_and_safety_margin():
    rows = [Q, E, G, E, Q, E, G, E]
    local = Policy(rows, 100 * M, 100 * M)
    assert local.fits({0, 4})
    peer = rows.copy()
    peer[0] = replace(Q, size=4 * M, h2d=17)
    combined = combine([rows, peer])
    assert combined[0].h2d == 21.25
    assert not Policy(combined, 100 * M, 100 * M).fits({0, 4})
    assert not Policy([replace(Q, d2h=33), *rows[1:]], 100 * M, 100 * M).fits({0, 4})
    assert not local.fits({0, 1})
    assert not local.fits({0, 2})
    assert not Policy(rows, 100 * M, 6 * M).fits({0, 4})
    assert Policy(rows, 12 * M, 100 * M).fits({0})
    assert not Policy(rows, 11 * M, 100 * M).fits({0})
    assert combine([rows, [replace(Q, replay=0), *rows[1:]]])[0].size == 0
    with pytest.raises(RuntimeError):
        combine([rows, [G, *rows[1:]]])


def test_no_residency_and_tail_window():
    hot_moe = replace(E, replay=100)
    rows = [Q, hot_moe, G, E, Q, E, G, E, Q, E]
    plan = Policy(rows, 100 * M, 100 * M)
    plan.seed()
    assert plan.active == {1, 4}
    assert not plan.fits({8})
    assert not Policy(rows, 100 * M, 12 * M).fits({0, 4})
    plan.observe([({}, set())])
    plan.observe([({}, set())])
    assert plan.active == {1, 4}
    plan.observe([({4: (0.2, 0.2)}, set())])
    assert plan.active == {1}
    plan.observe([({1: (1.1, 0.05)}, set())])
    assert not plan.active
    plan = Policy(rows, 100 * M, 100 * M)
    plan.seed()
    plan.observe([({}, plan.active.copy())])
    assert not plan.active


def test_pool_coalesces_and_never_waits_on_forward():
    pool = Pool(12 * M, torch.device("cpu"))
    leases = [Lease(pool) for _ in range(3)]
    for lease in leases:
        assert lease.allocate(3 * M)

    class Fence:
        ready = False

        def query(self):
            return self.ready

    fence = Fence()
    leases[1].written(fence)
    assert not Lease(pool).allocate(1)
    fence.ready = True
    replacement = Lease(pool)
    assert replacement.allocate(4 * M)
    assert replacement.start == 4 * M
    with pytest.raises(RuntimeError):
        replacement.view(4 * M, 1, torch.bfloat16)


def test_no_net_saving_no_selection():
    policy = Policy([replace(Q, pack=10), SKIP], 100 * M, 100 * M)
    policy.seed()
    assert not policy.active


def rank_probe(rank, path):
    import torch.distributed as dist

    from relax.backends.megatron.s1_runtime import _gather
    from relax.utils.distributed_utils import init_gloo_group

    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=path)
    try:
        init_gloo_group()
        costs = [replace(Q, h2d=100 if rank else 7), E, G, E, Q, E, G, E]
        combined = combine(_gather(costs))
        plan = Policy(combined, 100 * M, 100 * M)
        plan.seed()
        # The slow peer rules out QSA 0. MoE 1 can still run in that layer.
        assert plan.active == {1, 4}
        plan.observe(_gather(({4: (6, 6)} if rank else {}, set())))
        assert plan.active == {1}
        assert plan.blocked == {4}
    finally:
        dist.destroy_process_group()


def test_slowest_rank_controls_every_worker(tmp_path):
    import torch.multiprocessing as mp

    mp.spawn(rank_probe, args=((tmp_path / "s1-init").as_uri(),), nprocs=2, join=True)


def test_two_backward_reservations_survive_alternating_sizes():
    pool = Pool(12 * M, torch.device("cpu"))
    assert not Lease(pool).allocate(6 * M + 1)
    stream = object()
    leases = [Lease(pool) for _ in range(3)]
    for lease, size in zip(leases, (4, 2, 6), strict=True):
        assert lease.allocate(size * M)
        pool.retire(lease.start, [])
    first, second, third = leases
    first.acquire(stream)
    second.acquire(stream)
    assert (first.start, second.start) == (0, 6 * M)
    pool.retire(first.start, [])
    third.acquire(stream)
    assert third.start == 0
    pool.retire(second.start, [])
    pool.retire(third.start, [])
    assert not pool.active


def test_qkv_compact_on_first_replay_and_selected_layers_only():
    from types import SimpleNamespace

    from relax.backends.megatron.s1_runtime import Adaptive

    state = SimpleNamespace(split=None, step=3, micro=0)
    x = torch.randn(64, 36)
    views = x.split((8, 12, 4, 12), dim=1)
    project = Adaptive.compact_views(state, lambda: views)
    assert project() is views
    state.step = 0
    assert project()[3].is_contiguous()
    with torch.no_grad():
        assert project() is views
    state.micro = 1
    assert project() is views
    state.step = 3
    state.split = 2
    with torch.no_grad():
        assert project() is views
    q, k, v, gate = project()
    assert q is views[0] and k is views[1] and v is views[2]
    assert gate.is_contiguous() and gate.untyped_storage().nbytes() == gate.nbytes
    torch.testing.assert_close(gate, views[3], atol=0, rtol=0)


def test_prefetch_waits_for_moe_backward(monkeypatch):
    from types import SimpleNamespace

    from relax.backends.megatron.s1_runtime import Adaptive

    events = []
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: "compute")
    copy_stream = SimpleNamespace(wait_stream=lambda src: events.append(("copy_wait", src)))
    previous = SimpleNamespace(
        ready=None, manager=SimpleNamespace(h2d=copy_stream), reload=lambda: events.append("prefetch")
    )
    state = SimpleNamespace(split=14, handle=lambda: previous, step=3)
    attn = Adaptive.wrap(state, SimpleNamespace(training=True), lambda x: (x * 2, None), 14)
    x = torch.ones(1, requires_grad=True)
    x.register_hook(lambda _: events.append("attention_backward"))
    hidden, _ = attn(x)
    state.handle = None
    out = hidden * 3
    out.register_hook(lambda _: events.append("moe_backward"))
    assert not events
    out.backward()
    assert events == ["moe_backward", ("copy_wait", "compute"), "prefetch", "attention_backward"]
    assert x.grad.item() == 6

    events.clear()
    state.split = None
    state.handle = lambda: previous
    attn(x)[0].backward()
    assert events == ["attention_backward"]


def test_stage_only_when_next_qsa_window_is_long_enough():
    rows = [Q, E, G, E, Q, E]
    assert Policy(rows, 100 * M, 100 * M).can_stage(0)
    assert not Policy(rows, 100 * M, 100 * M).can_stage(4)
    rows[4] = replace(Q, forward=7.4)
    assert not Policy(rows, 100 * M, 100 * M).can_stage(0)
    rows[4] = replace(Q, forward=7.5)
    assert Policy(rows, 100 * M, 100 * M).can_stage(0)


def test_stage_after_qkv_requires_a_safe_window_on_every_rank():
    rows = [Q, E, G, E, replace(Q, post_qkv=8), E]
    assert Policy(rows, 100 * M, 100 * M).can_stage(0, after_qkv=True)
    for tail in [7, 0]:
        peer = [*rows[:4], replace(Q, post_qkv=tail), E]
        policy = Policy(combine([rows, peer]), 100 * M, 100 * M)
        assert policy.can_stage(0)
        assert not policy.can_stage(0, after_qkv=True)


def test_admission_protects_earlier_d2h_window():
    window = replace(Q, post_qkv=8)
    rows = [G, E, G, E, window, E, G, E, G, E, G, E, window, E]
    plan = Policy(rows, 32 * M, 100 * M)
    assert plan.fits({1, 4}) and plan.fits({1, 8})
    assert not plan.fits({1, 4, 8})
    plan.seed()
    assert plan.active == {0, 4}
    assert all(plan.can_stage(i) for i in plan.active)
    plan.observe([({}, {4})])
    plan.observe([({}, set())])
    plan.observe([({}, set())])
    assert plan.active == {0, 6}
    assert not plan.can_stage(4)


def test_fractional_pool_admission_preserves_margin():
    budget = int(1.75 * (1 << 30))
    rows = [replace(Q, size=801 * M), E, G, E]
    assert Policy(rows, budget, 10 << 30).fits({0})
    rows[0] = replace(Q, size=865 * M)
    assert not Policy(rows, budget, 10 << 30).fits({0})


def test_host_budget_admits_nine_saves_and_demotes_when_tight():
    dense = replace(Q, size=801 * M)
    layers = [replace(G, size=0), SKIP] * 3 + [dense, SKIP]
    layers *= 10
    selected = {8 * i + 6 for i in range(9)}
    plan = Policy(layers, 1792 * M, 10 << 30)
    plan.seed()
    assert plan.active == selected
    tight = Policy(layers, 1792 * M, 8 << 30)
    tight.seed()
    assert len(tight.active) == 8 and tight.active < selected


def test_rank_mixed_modules_with_disjoint_transfer_windows():
    # A hot expert wins against QSA in the same layer. Farther along, GDN beats a costly expert.
    fast = replace(E, replay=20)
    layers = [Q, fast, G, E, G, E, G, E, Q, E, G, E, G, E]
    plan = Policy(layers, 32 * M, 100 * M)
    plan.seed()
    assert plan.active == {1, 4, 8}
    assert not plan.can_stage(1)
    assert plan.can_stage(4)
    # A large gap before packing must not be charged to the transfer window.
    short = Policy([replace(G, d2h=33), replace(E, forward=100), G, E, Q, E, G, E], 32 * M, 100 * M)
    assert not short.fits({0, 4})
    assert not short.fits({1, 2})
    assert not short.fits({6})
