# Copyright (c) 2026 Relax Authors. All Rights Reserved.
from collections import Counter
from contextlib import nullcontext
from contextvars import ContextVar
from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron import adaptive_offload_ops as ops
from relax.backends.megatron import adaptive_offload_runtime as runtime
from relax.backends.megatron.adaptive_offload_plan import Candidate, choose, choose_tiers
from relax.backends.megatron.adaptive_offload_runtime import MIB, AdaptiveOffloadRuntime


def _choose(costs, host, groups=40, width=1):
    bids = {k: Candidate(n, gain, 100, 1) for k, (n, gain) in costs.items()}
    return choose(bids, [50] * groups, (0.03, 0.03), 100, host, width)


def test_all_fit_skips_knapsack(monkeypatch):
    from relax.backends.megatron import adaptive_offload_plan

    monkeypatch.setattr(adaptive_offload_plan, "_merge", lambda *args: pytest.fail("unnecessary host DP"))
    costs = {(n, "mlp.up"): (1, 0.5) for n in range(1, 40)}
    assert _choose(costs, 39).plan.keys() == costs.keys()


def test_host_constraint_keeps_pareto_choices_instead_of_greedy():
    costs = {(4, "core"): (6, 9), (4, "qkv"): (5, 7), (5, "block.in_proj"): (5, 7), (6, "block.in_proj"): (5, 4)}
    assert _choose(costs, 10).plan.keys() == {(4, "qkv"), (5, "block.in_proj")}
    assert _choose(costs, 6).plan.keys() == {(4, "core")}
    assert not _choose(costs, 0).plan


def test_global_host_budget_uses_cheaper_alternative():
    costs = {(4, "core"): (8, 12), (4, "mlp.up"): (3, 5), (8, "block.in_proj"): (7, 11)}
    assert _choose(costs, 10).plan.keys() == {(4, "mlp.up"), (8, "block.in_proj")}
    assert _choose(costs, 15).plan.keys() == {(4, "core"), (8, "block.in_proj")}
    assert not _choose(costs, 0).plan


def test_final_checkpoint_without_prefetch_lead_recomputes():
    costs = {(39, "block.in_proj"): (3, 2), (40, "core"): (3, 5), (40, "mlp.down"): (3, 1), (2, "mlp.up"): (1, 0)}
    assert _choose(costs, 50).plan.keys() == {(39, "block.in_proj")}


def test_tiers_keep_dma_coverage_and_charge_resident_replay_against_prefetch():
    first, middle, last = (1, "block.in_proj"), (2, "experts.linear_fc2"), (3, "core")
    costs = {
        first: Candidate(4 * MIB, 1, 100, 1, 1),
        middle: Candidate(MIB, 0, 50, 3, 2),
        last: Candidate(MIB, 5, 0, 7, 5),
    }
    # Resident core leaves 1 ms at the end. Removing another 3 ms would
    # leave only (3 + 1) * 0.85 ms to reload 4 MiB at 1 ms/MiB.
    schedule, resident = choose_tiers(costs, [0, 6, 8], (1, 1), 5 * MIB, 4 * MIB, 2 * MIB)
    assert schedule.plan == {first: 0} and resident == {last: 0}
    assert schedule.trigger == {0: 1}
    # When the remaining gap permits, both may be kept, never over budget.
    _, resident = choose_tiers(costs, [0, 7, 8], (1, 1), 5 * MIB, 4 * MIB, 2 * MIB)
    assert resident == {last: 0, middle: MIB}
    _, resident = choose_tiers(costs, [0, 7, 8], (1, 1), 5 * MIB, 4 * MIB, 2 * MIB - 1)
    assert resident == {last: 0}


def test_resident_uses_independent_projection_costs_in_last_checkpoint():
    first, second = (4, "mlp.up"), (4, "mlp.down")
    costs = {first: Candidate(8, 1, 30, 1, 1), second: Candidate(1, 1, 20, 1, 1)}
    for budget in (1, 8, 9):
        dma, kept = choose_tiers(costs, [10, 10], (1, 1), 100, 100, budget, width=2)
        assert not dma.plan
        assert second in kept
        assert (first in kept) == (budget == 9)


def test_prefetch_can_cross_multiple_sparse_attention_boundaries():
    # 8 MiB takes just over 8 ms. Ten one-ms intervals with 15% headroom are needed.
    key = (3, "block.in_proj")
    s = choose({key: Candidate(8 * MIB, 3, 50, 1)}, [1] * 13, (1, 1), 10 * MIB, 10 * MIB)
    assert s.trigger == {2: 12}
    # An earlier production time cannot compensate for insufficient backward lead.
    assert not choose({key: Candidate(8 * MIB, 3, 500, 1)}, [1] * 12, (1, 1), 10 * MIB, 10 * MIB).plan


def test_removing_replay_shortens_deadline_and_shares_dma_queue():
    a, b = (1, "block.in_proj"), (2, "block.in_proj")
    costs = {a: Candidate(4 * MIB, 1, 100, 1), b: Candidate(4 * MIB, 5, 50, 5)}
    s = choose(costs, [0, 6, 3, 9], (1, 1), 10 * MIB, 10 * MIB)
    # Both must launch at entry to group 3. Group 1 shrinks from 6 to 1 ms.
    assert s.trigger == {0: 3, 1: 3}
    assert s.offsets == {1: 0, 0: 4 * MIB}
    # The two live checkpoints cannot share the same physical addresses.
    assert choose(costs, [0, 6, 3, 9], (1, 1), 7 * MIB, 10 * MIB).plan == {b: 1}


@pytest.fixture
def offload_setup(monkeypatch):
    monkeypatch.setattr(runtime, "_sorted_topk", lambda: ContextVar("checkpoint_sorted_topk", default=False))

    def layer():
        block = torch.nn.Identity()
        block.self_attention = torch.nn.Identity()
        return block

    manager = SimpleNamespace(
        device="meta", arena=SimpleNamespace(pool=torch.empty(12 << 30, device="meta", dtype=torch.uint8))
    )
    return manager, [layer() for _ in range(40)]


@pytest.fixture
def scheduler(offload_setup):
    return AdaptiveOffloadRuntime(*offload_setup, 10 << 30)


@pytest.fixture
def copies(scheduler, monkeypatch):
    """Run the production ring, packing and transfers on CPU with synchronous
    stream boundaries."""

    class Stream:
        def wait_stream(self, stream):
            pass

        def wait_event(self, event):
            pass

        def record_event(self, event=None):
            return SimpleNamespace(query=lambda: True)

    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", Stream)
    monkeypatch.setattr(torch.cuda, "Event", lambda **kwargs: object())
    s = scheduler
    s.pool = runtime.Pool(16 * 1024, torch.device("cpu"))
    s.host = torch.zeros(64 * 1024, dtype=torch.uint8)
    s.manager.d2h, s.manager.h2d, s.manager.stats = Stream(), Stream(), Counter()
    s.step = 4
    s.start_micro()
    return s


def test_split_budget_and_forward_release_deadlines(scheduler):
    s = scheduler
    assert s.pool.buffer.nbytes == 2 << 30
    assert s.resident_capacity == 8 << 30 and s.resident_buffer is None
    s.sizes = {(4, "core"): 85 * MIB, (8, "core"): 86 * MIB, (12, "core"): 1025 * MIB}
    s.measure = dict.fromkeys(s.sizes, 1)
    s.replay_ms = dict(s.measure)
    s.speeds = [1, 1]
    s.gaps = [2000] * 40
    s.slack = {(4, "core"): 4000, (8, "core"): 100, (12, "core"): 2000}
    s.select()
    assert s.plan == {(4, "core"): 3, (12, "core"): 11}
    # Two concurrent 50 MiB outputs cannot both use the same 85 ms D2H budget.
    s.sizes = {(4, "core"): 50 * MIB, (5, "block.in_proj"): 50 * MIB}
    s.measure = {(4, "core"): 4, (5, "block.in_proj"): 2}
    s.replay_ms = dict(s.measure)
    s.slack = dict.fromkeys(s.measure, 100)
    s.select()
    assert s.plan == {(4, "core"): 3}


def test_bandwidth_probe_reuses_buffers_and_orders_copies(scheduler, monkeypatch):
    s = scheduler
    events = []

    class Stream:
        def wait_stream(self, stream):
            events.append("producer")

        def wait_event(self, event):
            events.append("wait")

        def record_event(self, event=None):
            events.append("event")
            return len(events)

    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", Stream)
    monkeypatch.setattr(torch.cuda, "Event", lambda **kwargs: object())
    s.manager.d2h, s.manager.h2d = Stream(), Stream()
    s.host = torch.empty(MIB, dtype=torch.uint8)
    s.pool = runtime.Pool(2 * MIB, torch.device("cpu"))
    s.pool.buffer.fill_(1)
    s.micro = 0
    s.enter(1, False)
    assert not s.host.any() and not s.pool.buffer[MIB:].any()
    assert s.probe_mib == 1
    assert s.samples["d2d", 1] == [(2, 3)]
    assert s.samples["d2h"] == [(4, 5)] and s.samples["h2d"] == [(7, 8)]
    assert events == ["producer", "event", "event", "event", "event", "wait", "event", "event"]
    s.micro = 1
    s.enter(1, False)
    assert len(events) == 8


def test_resident_does_not_consume_dma_or_retain_the_source_across_microbatches(copies):
    s = copies
    local, transfer, last = (4, "experts.linear_fc2"), (4, "projection"), (40, "core")
    s.sizes = {local: 256, transfer: 256, last: 512}
    s.measure = {local: 0, transfer: 1, last: 1}
    s.replay_ms = s.local_gain = dict.fromkeys(s.sizes, 1)
    s.slack = dict.fromkeys(s.sizes, 100)
    s.gaps, s.speeds = [20] * 40, (1, 1)
    s.select()
    assert s.resident_buffer.nbytes == 768 and s.used == {3: 256}
    x = torch.arange(64, dtype=torch.float32, requires_grad=True)
    expected = x.detach().clone()
    s.finish(transfer, False, None, (x,))
    s.finish(local, False, None, (x,))
    s.finish(last, False, None, (x, x.to(torch.bfloat16)))
    with torch.no_grad():
        x.zero_()
    assert not s.hit(last)  # shadow replay must use the native kernel
    s.finish(last, True, None, (expected, expected.to(torch.bfloat16)))
    s.finish(local, True, None, (expected,))
    assert not s.consumed and not s.ready
    s.transfer(3)
    s.finish(transfer, True, None, (expected,))
    s.finish_shadow()
    assert s.hit(last) and s.hit(local) and s.hit(transfer)
    assert s.manager.stats == {"d2h_bytes": 256, "h2d_bytes": 256}
    assert s.consumed == {3}
    for t in (*s.read(last), *s.read(local)):
        assert not t.requires_grad
        torch.testing.assert_close(t.float(), expected)
    s.remove_slow({3: 0.2})
    assert set(s.plan) == {last, local}
    s.start_micro()
    assert not s.hit(last) and not s.hit(local)
    s.finish(local, False, None, (x,))
    torch.testing.assert_close(s.read(local)[0], x)


@pytest.mark.parametrize("d2d_ms", [0.001, 0.002])
def test_calibration_keeps_local_below_dma_screen_and_rejects_bad_shadow(copies, monkeypatch, d2d_ms):
    s = copies
    key = (1, "experts.linear_fc2")
    s.kinds[key] = ops.GROUPED
    s.sizes[key] = 2 * MIB
    s.probe_mib = 1
    # Two 2 MiB copies cost either 0.004 or 0.008 ms for the same 0.006 ms replay.
    for tag, ms in (("d2h", 0.03), ("h2d", 0.03), (("d2d", 1), d2d_ms), (key, 0.006), (("slack", key), 1)):
        s.samples[tag].append((SimpleNamespace(elapsed_time=lambda end, value=ms: value), None))
    s.calibrate()
    s.select()
    if d2d_ms == 0.002:
        assert key not in s.plan
        return
    assert s.local_gain[key] == pytest.approx(0.002)
    assert s.measure[key] == 0 and key in s.resident and not s.used
    s.checks = [(key, torch.tensor(True))]
    monkeypatch.setattr(runtime, "_gather", lambda local: [local, {key}])
    s.finish_shadow()
    assert not s.plan and not s.resident


def test_production_and_replay_timestamps_follow_two_layer_boundaries(scheduler, monkeypatch):
    s = scheduler
    s.width, s.groups = 2, 20
    events = []

    def mark(**kwargs):
        event = SimpleNamespace(record=lambda: events.append(len(events)))
        event.index = len(events)
        return event

    monkeypatch.setattr(torch.cuda, "Event", mark)
    s.start_micro()
    key = (36, "block.in_proj")
    s.produced(key)
    s.enter(39, True)
    s.enter(40, True)
    s.enter(37, True)
    assert events == [0, 1, 2]
    assert [(a.index, b.index) for a, b in s.samples["slack", key]] == [(0, 1)]
    assert [(a.index, b.index) for a, b in s.samples["gap", 19]] == [(1, 2)]
    s.start_micro()
    assert not s.producers and s.previous_replay is None


def test_calibration_and_single_microbatch_shadow(scheduler, monkeypatch):
    s = scheduler
    key = (4, "core")
    s.sizes = {key: 514 * MIB, (4, "mlp.up"): 32 * MIB}

    def gather(row):
        if isinstance(row, tuple):
            metrics, sizes = row
            assert metrics["d2h"] == 0.02 and metrics["h2d"] == 0.03
            assert metrics["d2d"] == pytest.approx(0.0005)
            return [row, (dict(metrics, d2h=0.04, h2d=0.01, d2d=0.001), {key: sizes[key]})]
        return [row]

    monkeypatch.setattr(runtime, "_gather", gather)
    s.probe_mib = 100

    def sample(ms):
        return (SimpleNamespace(elapsed_time=lambda end: ms), SimpleNamespace(query=lambda: True))

    s.samples.update(
        {
            "d2h": [sample(x) for x in (1, 2, 8)],
            "h2d": [sample(3)],
            ("d2d", 128): [sample(0.064)],
            ("d2d", 256): [sample(0.1)],
            ("d2d", 512): [sample(2.0)],
            ("slack", key): [sample(50)],
            ("gap", 4): [sample(60)],
            key: [sample(40)],
            (4, "mlp.up"): [sample(1)],
        }
    )
    s.advance(1)
    s.advance(2)
    assert not s.plan
    s.advance(3)
    assert s.speeds == [0.04, 0.03]
    assert s.measure[key] == pytest.approx(40 - 0.514)
    assert s.plan == {key: 3} and s.checking and not s.hit(key)
    s.checks = [(key, torch.tensor(True))]
    s.micro = 0
    s.advance(4)
    assert key in s.plan and not s.checking and not s.checks
    assert not s.hit(key)  # This microbatch has no saved local output.


def test_shadow_rejects_local_remote_and_missing_checks(scheduler, monkeypatch):
    s = scheduler
    keys = [(4, k) for k in ("core", "qkv", "mlp.up", "projection")]
    s.plan = dict.fromkeys(keys, 1)
    s.sizes = dict.fromkeys(keys, MIB)
    s.checking = True
    s.checks = [(keys[i], torch.tensor(ok)) for i, ok in [(0, True), (0, False), (1, True), (2, True)]]
    monkeypatch.setattr(runtime, "_gather", lambda bad: [bad, {keys[1]}])
    s.finish_shadow()
    assert s.plan == {keys[2]: 1} and not s.checking
    assert s.used == {1: MIB} and s.host_start == {1: 0}


def test_wait_threshold_and_cross_rank_rollback(scheduler, monkeypatch):
    s = scheduler
    a, b, c, d = (4, "core"), (4, "mlp.up"), (8, "qkv"), (12, "projection")
    s.sizes = {a: 100, b: 2, c: 4, d: 1}
    s.measure = {a: 10, b: 1, c: 2, d: 1}
    s.plan = {a: 1, b: 1, c: 2, d: 3}
    monkeypatch.setattr(runtime, "_gather", lambda slow: [slow, {1, 3}])
    s.remove_slow({1: 0.101, 2: 0.1})
    assert s.plan == {b: 1, c: 2}


def test_native_checkpoint_restores_routing_even_on_failure(scheduler):
    from relax.backends.megatron.checkpoint_offload_plan import CheckpointOffloadPlan

    flag = scheduler.sorted_topk
    scheduler.manager.adaptive_offload = scheduler
    config = SimpleNamespace(recompute_method="uniform", recompute_num_layers=1, pipeline_model_parallel_size=1)
    plan = CheckpointOffloadPlan(scheduler.manager, config, 40)
    block = SimpleNamespace(training=True)
    assert plan.checkpoint(block, 0, None, (), None, flag.get) == (True, None)
    assert plan.layer_limit == 0 and not flag.get()  # Keep native frozen-input handling.

    def fail():
        assert flag.get()
        raise RuntimeError("native failure")

    with pytest.raises(RuntimeError, match="native failure"):
        plan.checkpoint(block, 39, None, (), None, fail)
    assert not flag.get()


def test_two_layer_checkpoint_prefetch_precedes_both_replays():
    costs = {(i, "block.out_proj"): (1, 1) for i in range(1, 41)}
    s = _choose(costs, 40, groups=20, width=2)
    assert s.plan == {(i, "block.out_proj"): (i - 1) // 2 for i in range(1, 39)}
    assert s.trigger == {i: i + 1 for i in range(19)}


def test_native_pack_reserves_upper_bound_and_skips_absent_long_queries(copies):
    s = copies
    s.native_mok, s.max_tokens = True, 128
    key = (4, "core")
    s.width = 2
    s.kinds[key] = ops.CORE
    for rows in (12, 32):
        o = torch.ones(1, rows, 2, 8, dtype=torch.bfloat16)
        lse = torch.ones(1, rows, 2)
        s.finish(key, True, SimpleNamespace(record=lambda: None), (o, lse))
    assert s.sizes[key] == 128 * 2 * (8 * 2 + 4)
    s.plan = {key: 1}
    s.offsets = {1: 0}
    s.layout()
    s.step = 4
    s.start_micro()
    s.finish(key, False, None, (o, lse))
    assert s.manager.stats["d2h_bytes"] == o.nbytes + lse.nbytes and s.hit(key)
    s.pool.buffer.zero_()
    s.transfer(1)
    assert all(torch.equal(a, b) for a, b in zip(s.read(key), (o, lse), strict=True))
    s.start_micro()
    s.transfer(1)
    assert not s.hit(key) and not s.ready
    assert s.run(0, lambda: 123) == 123


@pytest.mark.parametrize(
    ("native_mok", "width", "key"),
    [(True, 2, (4, "core")), (False, 1, (3, "block.out_proj")), (False, 1, (3, "mlp.up"))],
)
def test_gdn_packed_checkpoint_preserves_training_dispatch_and_native_gradients(offload_setup, native_mok, width, key):
    from torch.utils.checkpoint import checkpoint

    modes = []

    def backend(*, q, v, **kwargs):
        assert kwargs.get("enable_fwd_cp_cache", True)
        modes.append((torch.is_grad_enabled(), q.requires_grad))
        return q * v, None

    manager, layers = offload_setup
    att = layers[2].self_attention
    att.training, att.cp_size, att.gdn_backend = True, 1, "fla"
    if native_mok:
        backend.__module__ = "fla.ops.gated_delta_rule"
    att.gated_delta_rule = backend
    scheduler = AdaptiveOffloadRuntime(manager, layers, 10 << 30, native_mok=native_mok, width=width)
    scheduler.sizes = {key: MIB, (3, "block.in_proj"): MIB}
    scheduler.plan = {key: (key[0] - 1) // width}
    scheduler.gdn_dependencies[key].add(3)
    scheduler.layout()
    cu = torch.tensor([0, 2], dtype=torch.int32)

    def group(x):
        return att.gated_delta_rule(q=x + 1, v=x * 2, cu_seqlens=cu, cp_context=None)[0]

    x = torch.tensor([[1.0, 2.0]], requires_grad=True)
    y = checkpoint(group, x, use_reentrant=True)
    y.sum().backward()
    torch.testing.assert_close(x.grad, 4 * x.detach() + 2)
    assert modes == [(True, True), (True, True)]

    # After pruning all downstream results, the input projection alone needs no alignment.
    scheduler.plan = {(3, "block.in_proj"): 2 // width}
    scheduler.layout()
    with torch.no_grad():
        group(x)
    assert modes[-1] == (False, False)


def test_gdn_alignment_is_limited_to_dependent_packed_outputs(scheduler):
    modes = []

    def backend(*, q, v, **kwargs):
        modes.append(torch.is_grad_enabled())
        return q + v, v

    att = SimpleNamespace(gated_delta_rule=backend, training=True)
    rule = scheduler._consistent_gdn(att, 3)
    scheduler.plan = {(3, "block.out_proj"): 0}
    scheduler.sizes = {(3, "block.out_proj"): MIB}
    scheduler.gdn_dependencies[3, "block.out_proj"].add(3)
    scheduler.layout()
    x = torch.ones(1, 2)
    data = dict(q=x, v=x, cu_seqlens=torch.tensor([0, 2], dtype=torch.int32))
    with torch.no_grad():
        out, state = rule(**data)
        assert not out.requires_grad and not state.requires_grad and not x.requires_grad
        rule(**data, cp_context=object())
        scheduler._consistent_gdn(att, 2)(**data)
        att.training = False
        rule(**data)
    assert modes == [True, False, False, False]


def test_continuous_d2h_prefetch_keeps_live_checkpoint_and_avoids_duplicate_reads(copies):
    s = copies
    a, b, c = (4, "core"), (8, "qkv"), (9, "block.in_proj")
    s.sizes = {a: 10240, b: 4096, c: 4096}
    s.measure = dict.fromkeys(s.sizes, 1)
    s.replay_ms = dict(s.measure)
    s.speeds = [1, 1]
    s.gaps = [10] * 40
    s.slack = {a: 100, b: 60, c: 30}
    s.select()
    s.checking = False
    for key, n in s.sizes.items():
        s.finish(key, False, None, (torch.full((n,), key[0], dtype=torch.uint8),))
        assert s.host.count_nonzero() == s.manager.stats["d2h_bytes"]
    assert s.manager.stats["d2h_bytes"] == 18432
    s.pool.buffer.zero_()
    s.enter(10, True)
    assert torch.all(s.read(c)[0] == 9)
    s.enter(9, True)
    assert s.manager.stats["h2d_bytes"] == 8192
    live = s.read(b)[0]
    assert torch.all(live == 8)
    s.enter(5, True)
    assert torch.all(s.read(a)[0] == 4)
    s.enter(5, True)
    assert s.manager.stats["h2d_bytes"] == 18432


def test_ring_pressure_recomputes_locally_and_only_prunes_at_step_boundary(copies, monkeypatch):
    s = copies
    first, second = (4, "core"), (4, "mlp.down")
    s.plan = {first: 1, second: 1}
    s.offsets = {1: 0}
    s.sizes = {first: 8192, second: 4096}
    s.measure = {first: 1, second: 2}
    s.layout()
    pending = SimpleNamespace(query=lambda: False)
    assert s.pool.take(10240) == 0
    s.pool.retire(0, [pending])
    with monkeypatch.context() as patch:
        patch.setattr(runtime, "_gather", lambda _: pytest.fail("mid-step collective"))
        s.finish(first, False, None, (torch.ones(8192, dtype=torch.uint8),))
        x = torch.ones(4096, dtype=torch.uint8)
        s.finish(second, False, None, (x,))
        assert not s.hit(first) and s.hit(second) and not s.pool.waits
        assert s.plan == {first: 1, second: 1}
        s.transfer(1)
        torch.testing.assert_close(s.read(second)[0], x)
    s.remove_slow({})
    assert s.plan == {second: 1}


@pytest.mark.parametrize("resident", [False, True])
def test_expert_gemm_reuses_only_matching_local_splits(copies, resident, monkeypatch):
    s = copies
    op = "experts.linear_fc2" if resident else "experts.linear_fc1"
    key = (4, op)
    s.sizes, s.measure, s.local_gain = {key: 256}, {key: 0 if resident else 1}, {key: 1}
    s.slack, s.replay_ms = {key: 20}, {key: 1}
    s.gaps, s.speeds = [20] * 40, (1, 1)
    s.select()
    s.checking = False
    calls = []
    x = torch.arange(32, dtype=torch.bfloat16).view(8, 4)

    def gemm(weights, inputs, outputs, quantizers, dtype, **kwargs):
        calls.append(kwargs["m_splits"])
        outputs[0].copy_(torch.cat([a @ b.T for a, b in zip(inputs, weights, strict=True)]))

    kernel = ops._grouped_gemm(gemm)
    weights = [torch.eye(4, dtype=x.dtype), -torch.eye(4, dtype=x.dtype)]

    def forward(splits):
        out = torch.empty_like(x)
        kernel(weights, x.split(splits), [out], None, x.dtype, single_output=True, m_splits=splits)
        return out

    monkeypatch.setattr(ops, "install_backend", lambda _: None)
    s.active_layer = 4
    run = ops.wrap_operator(s, key, ops.GROUPED, "te_grouped", forward)
    with torch.no_grad():
        expected = run([3, 5])
    s.pool.buffer.zero_()
    s.enter(5, True)
    assert s.manager.stats["d2h_bytes"] == (0 if resident else x.nbytes)
    assert bool(s.manager.stats["h2d_bytes"]) == (not resident)
    torch.testing.assert_close(run([3, 5]), expected)
    s.start_micro()
    with torch.no_grad():
        run([3, 5])
    s.enter(5, True)
    torch.testing.assert_close(run([5, 3]), torch.cat((x[:5], -x[5:])))
    assert calls == [[3, 5], [3, 5], [5, 3]] and s.count["fallback", "signature"] == 1
    s.start_micro()
    torch.testing.assert_close(run([3, 5]), expected)
    assert len(calls) == 4


def test_expert_budget_uses_largest_rank_and_oversize_recomputes(copies, monkeypatch):
    s = copies
    key = (4, "experts.linear_fc2")
    s.kinds[key] = ops.GROUPED
    s.sizes = {key: 2 * MIB}
    s.probe_mib = 1
    for name, ms in [("d2h", 0.03), ("h2d", 0.04), (("d2d", 1), 0.001), (key, 1.5), (("fwd", 1), 1), (("bwd", 1), 1)]:
        s.samples[name].append((SimpleNamespace(elapsed_time=lambda end, value=ms: value), None))
    monkeypatch.setattr(runtime, "_gather", lambda row: [row, (row[0], {key: 4 * MIB})])
    s.calibrate()
    assert s.sizes[key] == 4 * MIB and s.measure[key] > 0
    s.plan = {key: 1}
    s.layout()
    s.finish(key, False, None, (torch.empty(4 * MIB + 2, dtype=torch.uint8),))
    assert not s.hit(key) and s.count["fallback", "size"] == 1


class _CoreAttention(torch.nn.Module):
    def __init__(self, dropout=0.0):
        super().__init__()
        self.dropout = dropout

    def forward(self, q, k, v):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout, is_causal=True)


class _DecoderLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.expand = torch.nn.Linear(8, 24)
        self.core_attention = _CoreAttention()
        self.reduce = torch.nn.Linear(8, 8, bias=False)
        self.routing_calls = 0

    def forward(self, x):
        q, k, v = self.expand(x).chunk(3, dim=-1)
        y = self.reduce(self.core_attention(q, k, v))
        # Native, non-candidate work must still execute in both passes.
        self.routing_calls += 1
        return y + y.topk(1, dim=-1).values


def _cpu_runtime(copies, layers, width=1):
    s = AdaptiveOffloadRuntime(copies.manager, layers, 10 << 30, width=width)
    s.pool, s.host = copies.pool, copies.host
    s.step = 3
    return s


@pytest.mark.parametrize("keep_attention", [True, False])
def test_real_checkpoint_recovers_attention_and_projection_gradients(copies, keep_attention):
    from torch.utils.checkpoint import checkpoint

    block = _DecoderLayer()
    layers = [block, torch.nn.SiLU(), torch.nn.Identity()]
    x = torch.randn(2, 2, 5, 8)
    grad = torch.randn_like(x)

    def run():
        block.zero_grad(set_to_none=True)
        block.routing_calls = 0
        source = x.clone().requires_grad_()
        y = source
        for layer in layers:
            y = checkpoint(layer, y, use_reentrant=True)
        y.backward(grad)
        assert block.routing_calls == 2
        return [y.detach(), source.grad, *(p.grad for p in block.parameters())]

    reference = run()
    s = _cpu_runtime(copies, layers)
    projection, attention, other = (1, "expand"), (1, "core_attention"), (1, "reduce")
    assert s.kinds == {projection: ops.LINEAR, other: ops.LINEAR, attention: ops.CORE}
    keep, move = (attention, projection) if keep_attention else (projection, attention)
    s.sizes = dict.fromkeys(s.kinds, 4096)
    s.measure = {keep: 0, move: 1}
    s.local_gain = s.replay_ms = dict.fromkeys(s.measure, 1)
    s.slack = dict.fromkeys(s.measure, 100)
    s.gaps, s.speeds = [0, 10, 10], [1, 1]
    s.select()
    assert s.resident == {keep: 0} and set(s.plan) == {move, keep}
    for i in range(2):
        s.count.clear()
        actual = run()
        assert s.count["save", move[1]] == s.count["resident", keep[1]] == 1
        assert s.count["read", other[1]] == 0
        assert s.count["read", move[1]] == s.count["read", keep[1]] == 1
        payload = 3 * x.nbytes if keep_attention else x.nbytes + x.numel() // 8 * 4
        assert s.manager.stats["d2h_bytes"] == (i + 1) * payload
        # The prefetch coalesces the checkpoint including 256-byte alignment.
        assert s.manager.stats["h2d_bytes"] == (i + 1) * ((payload + 255) // 256 * 256)
        assert len(s.spec[attention]) == 2  # O and non-contiguous LSE.
        for a, b in zip(actual, reference, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        if i == 0:
            assert s.checking
            s.finish_shadow()
            assert set(s.plan) == {move, keep} and not s.checking
            s.step = 4


def test_ambiguous_calls_tied_modules_and_stochastic_attention_recompute(copies):
    shared = torch.nn.Linear(8, 8)
    first = torch.nn.Sequential(shared, shared)
    second = torch.nn.Sequential(_CoreAttention(dropout=0.2))
    both = torch.nn.Linear(8, 8)
    s = _cpu_runtime(copies, [first, second, torch.nn.Sequential(both), torch.nn.Sequential(both)])
    assert s.kinds == {(1, "0"): ops.LINEAR, (2, "0"): ops.CORE}
    s.plan = {(1, "0"): 0, (2, "0"): 1}
    s.sizes = dict.fromkeys(s.plan, 4096)
    s.offsets = {0: 0, 1: 4096}
    s.layout()
    with torch.no_grad():
        x = torch.randn(1, 2, 5, 8)
        first(x)
        assert (1, "0") in s.ambiguous and not s.spec
        s.active_layer = 2
        second[0](x, x, x)
        assert not s.spec
    assert not s.hit((1, "0")) and not s.hit((2, "0"))


def test_gdn_dependency_follows_execution_not_layer_number(copies, monkeypatch):
    class Block(torch.nn.Module):
        cp_size, gdn_backend = 1, "fla"

        def __init__(self):
            super().__init__()
            self.before = torch.nn.Linear(4, 4)
            self.after = torch.nn.Linear(4, 4)

        def gated_delta_rule(self, *, q, v):
            return q * v, None

        def forward(self, x):
            y = self.before(x)
            return self.after(self.gated_delta_rule(q=y, v=y)[0])

    layers = [torch.nn.Identity(), torch.nn.Identity(), torch.nn.Identity(), Block(), torch.nn.Linear(4, 4)]
    s = _cpu_runtime(copies, layers, width=2)
    assert s.groups == 3
    s.step = 0
    monkeypatch.setattr(torch.cuda, "Event", lambda **kwargs: SimpleNamespace(record=lambda: None))
    with torch.no_grad():
        x = torch.ones(2, 4)
        for layer in layers:
            x = layer(x)
    assert not s.gdn_dependencies[4, "before"]
    assert s.gdn_dependencies[4, "after"] == {4}
    assert not s.gdn_dependencies[5, "Linear"]


def test_te_local_replay_preserves_surrounding_communication_and_gradients(copies, monkeypatch):
    from torch.utils.checkpoint import checkpoint

    calls = Counter()

    def gemm(weight, x, **kwargs):
        calls["gemm"] += 1
        return x @ weight.T, None, None, None

    local_gemm = ops._linear_gemm(gemm)

    class LocalLinear(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            ctx.save_for_backward(x, w)
            calls["gather"] += 1
            y, _, _, _ = local_gemm(w, x)
            calls["reduce"] += 1
            return y

        @staticmethod
        def backward(ctx, dy):
            x, w = ctx.saved_tensors
            return dy @ w, dy.T @ x

    class Linear(torch.nn.Module):
        __module__ = "transformer_engine.pytorch.module.linear"

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(4, 3))

        def forward(self, x):
            return LocalLinear.apply(x, self.weight)

    monkeypatch.setattr(ops, "install_backend", lambda _: None)
    layer = torch.nn.Sequential(Linear())
    s = _cpu_runtime(copies, [layer])
    key = (1, "0")
    assert s.kinds == {key: ops.LINEAR}
    s.sizes, s.plan, s.resident = {key: 256}, {key: 0}, {key: 0}
    s.resident_buffer = torch.empty(256, dtype=torch.uint8)
    x = torch.randn(5, 3, requires_grad=True)
    grad = torch.randn(5, 4)
    y = checkpoint(layer, x, use_reentrant=True)
    y.backward(grad)
    torch.testing.assert_close(y, x @ layer[0].weight.T)
    torch.testing.assert_close(x.grad, grad @ layer[0].weight)
    torch.testing.assert_close(layer[0].weight.grad, grad.T @ x)
    assert calls == {"gather": 2, "reduce": 2, "gemm": 1}
    assert s.active_layer is None
    assert ops._ACTIVE.get() is None


@pytest.mark.parametrize("tick_ms", [0.05, 1.0])
def test_native_checkpoint_profiles_three_steps_then_checks_before_reuse(copies, monkeypatch, tick_ms):
    from torch.utils.checkpoint import checkpoint

    class Event:
        clock = 0

        def __init__(self, **kwargs):
            self.time = None

        def record(self):
            Event.clock += 1
            self.time = Event.clock

        def query(self):
            return self.time is not None

        def elapsed_time(self, other):
            return (other.time - self.time) * tick_ms

    def record_event(self, event):
        event.record()
        return event

    layers = [torch.nn.Sequential(torch.nn.Linear(8, 8)), torch.nn.Sequential(torch.nn.Linear(8, 8))]
    s = _cpu_runtime(copies, layers)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(type(s.manager.d2h), "record_event", record_event)
    s.step = 0
    x = torch.randn(2, 8)
    for step in range(5):
        s.advance(step)
        if step < 3:
            assert not s.checking and not s.plan
        elif step == 3:
            assert s.checking and set(s.plan) == {(1, "0"), (2, "0")}
        else:
            assert not s.checking and (2, "0") in s.resident
            assert ((1, "0") in s.plan) == (tick_ms <= 0.1)
        y = x.clone().requires_grad_()
        for layer in layers:
            y = checkpoint(layer, y, use_reentrant=True)
        y.sum().backward()
        assert s.micro == 0 and s.active_layer is None
        if step < 3:
            assert len(s.samples["d2h"]) == len(s.samples["h2d"]) == step + 1
            assert len(s.samples[1, "0"]) == len(s.samples[2, "0"]) == step + 1
        elif step == 3:
            assert len(s.checks) == 2 and all(flag for _, flag in s.checks)
        else:
            assert s.count["read", "0"] == len(s.plan)


def test_odd_mixed_tensor_sizes_preserve_native_field_order_and_stride(copies):
    key = (1, "core_attention")
    s = copies
    s.plan, s.sizes, s.offsets = {key: 0}, {key: 256}, {0: 0}
    s.layout()
    out = torch.arange(9, dtype=torch.bfloat16).view(3, 3).T
    lse = torch.arange(3, dtype=torch.float32)
    expected = (out, lse, None, 3)
    s.kernel(key, False, ("attention",), lambda: expected)
    s.transfer(0)
    restored = s.kernel(key, True, ("attention",), lambda: pytest.fail("unexpected recomputation"))
    torch.testing.assert_close(restored, expected, check_stride=True)
    assert s.manager.stats["d2h_bytes"] == 30


def test_side_stream_never_overwrites_or_consumes_compute_stream_storage(copies):
    s = copies
    key = (1, "projection")
    s.sizes, s.plan, s.resident = {key: 256}, {key: 0}, {key: 0}
    s.resident_buffer = torch.empty(256, dtype=torch.uint8)
    expected = torch.ones(8)
    s.kernel(key, False, (), lambda: expected)
    s.compute_stream = object()
    actual = s.kernel(key, True, (), lambda: expected + 1)
    torch.testing.assert_close(actual, expected + 1)
    assert s.count["read", "projection"] == 0
    torch.testing.assert_close(s.spec[key][0], expected)
