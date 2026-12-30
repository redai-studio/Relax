# Copyright (c) 2026 Relax Authors. All Rights Reserved.
import sys
from collections import Counter
from contextlib import nullcontext
from contextvars import ContextVar
from types import SimpleNamespace

import pytest
import torch

from relax.backends.megatron import adaptive_offload_runtime as runtime
from relax.backends.megatron import adaptive_offload_submodules as submodules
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
    assert s.pool.buffer.nbytes == 4 << 30
    assert s.resident_capacity == 6 << 30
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
    key = (4, "self_attention")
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
    assert s.plan == {key: 3} and s.checking and key not in s.spec
    s.checks = [(key, torch.tensor(True))]
    s.micro = 0
    s.advance(4)
    assert key in s.plan and not s.checking and not s.checks
    assert key not in s.spec  # This microbatch has no saved local output.


def test_shadow_rejects_local_remote_and_missing_checks(scheduler, monkeypatch):
    s = scheduler
    keys = [(4, k) for k in ("core", "qkv", "mlp.up", "projection")]
    s.plan = dict.fromkeys(keys, 1)
    s.sizes = dict.fromkeys(keys, MIB)
    s.checking = True
    s.shadow_keys = set(keys)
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

    scheduler.step = 4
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
    s.shadow_keys.clear()
    for key, n in s.sizes.items():
        s._stage(key, (torch.full((n,), key[0], dtype=torch.uint8),))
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


def test_ring_pressure_skips_staging_and_only_prunes_at_step_boundary(copies, monkeypatch):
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
        s._stage(first, (torch.ones(8192, dtype=torch.uint8),))
        x = torch.ones(4096, dtype=torch.uint8)
        s._stage(second, (x,))
        assert first not in s.spec and second in s.spec and not s.pool.waits
        assert s.plan == {first: 1, second: 1}
        s.transfer(1)
        torch.testing.assert_close(s.read(second)[0], x)
    s.remove_slow({})
    assert s.plan == {second: 1}


def _clock(s, monkeypatch, tick_ms):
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

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(type(s.manager.d2h), "record_event", record_event)


@pytest.mark.parametrize("legacy", [False, True])
def test_submodule_preserves_fused_grad_parameter(monkeypatch, legacy):
    from relax.backends.megatron.adaptive_offload_submodules import _saved_hooks

    v1 = SimpleNamespace(CPUOffloadEnabled=False)
    te = SimpleNamespace(NVTE_CPU_OFFLOAD_V1=legacy, v1_code_path=v1, OFFLOAD_SYNCHRONIZER=None)
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.cpu_offload", te)

    def enabled():
        return v1.CPUOffloadEnabled if legacy else te.OFFLOAD_SYNCHRONIZER is not None

    class Fused(torch.autograd.Function):
        @staticmethod
        def forward(ctx, weight):
            ctx.save_for_backward(weight)
            ctx.original = weight if enabled() else None
            return weight.clone()

        @staticmethod
        def backward(ctx, grad):
            weight = ctx.original if ctx.original is not None else ctx.saved_tensors[0]
            weight.grad_added_to_main_grad = True
            return grad

    p = torch.nn.Parameter(torch.ones(1))
    p.grad_added_to_main_grad = False
    with _saved_hooks(lambda t: t, lambda t: t):
        y = Fused.apply(p)
    assert not enabled()
    y.sum().backward()
    assert p.grad_added_to_main_grad and torch.equal(p.grad, torch.ones_like(p))
    with pytest.raises(ValueError, match="interrupted"), _saved_hooks(lambda t: t, lambda t: t):
        raise ValueError("interrupted")
    assert not enabled()


class _SplitDecoderLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(8, 8))
        self.calls = Counter()

    def _forward_attention(self, hidden_states, *, rotary):
        self.calls["self_attention"] += 1
        x = hidden_states @ self.weight
        # Non-contiguous saved view and repeated access to the same storage.
        return (x.T.sin() + x.T.cos()).T + rotary[0], None

    def _forward_mlp(self, x):
        self.calls["mlp"] += 1
        return (x @ self.weight).tanh()

    def forward(self, x, pos):
        x, context = self._forward_attention(hidden_states=x, rotary=(pos,))
        return self._forward_mlp(x), context


def _submodules(copies, layers, monkeypatch):
    s = AdaptiveOffloadRuntime(copies.manager, layers, 10 << 30)
    s.host = copies.host[:768]  # One DMA slot, the other sublayer must replay.
    s.pool = copies.pool
    s.manager.device = torch.device("cpu")
    s.manager.empty = s.pool.buffer[:0]
    s.manager.persistent = {p.untyped_storage()._cdata for layer in layers for p in layer.parameters()}
    s.manager.is_discarded = lambda tensor: False
    s.manager.adaptive_offload = s
    s.resident_capacity = 256
    _clock(s, monkeypatch, 0.05)
    return s


def test_submodule_moe_margin_accepts_larger_payload_without_copying_padding(copies, monkeypatch):
    block = torch.nn.Sequential()
    block.add_module("mlp", torch.nn.SiLU())
    block.is_moe_layer = True
    s = _submodules(copies, [block], monkeypatch)
    s.start_micro()
    key = (1, "mlp")
    # 20 aligned pages of activations become 23 pages of reserved capacity.
    block(torch.randn(1280, requires_grad=True))
    assert s.sizes[key] == 5888
    s.step, s.plan, s.offsets = 4, {key: 0}, {0: 0}
    s.host = copies.host
    s.layout()
    x = torch.randn(1408, requires_grad=True)
    expected = torch.autograd.grad(torch.nn.functional.silu(x).sum(), x)[0]
    s.checkpoint(0, block, (x,), lambda: pytest.fail("unexpected replay")).sum().backward()
    torch.testing.assert_close(x.grad, expected)
    assert s.packed[0] == 5632 and s.count["read", "mlp"] == 1
    assert not s.invalid


@pytest.mark.parametrize("corrupt", [False, True])
def test_submodule_policy_native_replay_shadow_and_live_gradients(copies, monkeypatch, corrupt):
    from megatron.core import tensor_parallel
    from megatron.core.tensor_parallel import random as tp_random

    from relax.backends.megatron.checkpoint_offload_plan import CheckpointOffloadPlan

    # Keep the actual Megatron reentrant checkpoint, isolating CUDA RNG only.
    monkeypatch.setattr(tp_random, "_get_all_rng_states", lambda: (torch.get_rng_state(),))
    monkeypatch.setattr(tp_random, "_set_all_rng_states", torch.set_rng_state)
    first = _SplitDecoderLayer()
    last = torch.nn.Sequential()
    last.add_module("mlp", torch.nn.SiLU())
    layers = [first, last]
    x, pos = (torch.randn(8, 8, requires_grad=True) for _ in range(2))
    expected = last(first(x, pos)[0])
    expected.sum().backward()
    grads = [t.grad.clone() for t in (x, pos, first.weight)]
    s = _submodules(copies, layers, monkeypatch)
    cfg = SimpleNamespace(recompute_method="uniform", recompute_num_layers=1, pipeline_model_parallel_size=1)
    plan = CheckpointOffloadPlan(s.manager, cfg, len(layers))
    original = s.transfer

    def transfer(group):
        if corrupt and s.step == 3:
            s.host[0] ^= 1
        original(group)

    monkeypatch.setattr(s, "transfer", transfer)
    for step in range(6 if corrupt else 5):
        s.advance(step)
        first.calls.clear()
        for t in (x, pos, first.weight):
            t.grad = None
        y = x
        for index, layer in enumerate(layers):
            inputs = (y, pos) if index == 0 else (y,)
            y, _ = plan.checkpoint(
                layer, index, layer, inputs, None, lambda: tensor_parallel.checkpoint(layer, False, *inputs)
            )
            if index == 0:
                y = y[0]
        y.sum().backward()
        torch.testing.assert_close(y, expected)
        for tensor, grad in zip((x, pos, first.weight), grads, strict=True):
            torch.testing.assert_close(tensor.grad, grad)
        if step < 3:
            assert not s.plan and len(s.samples["d2h"]) == step + 1
            assert s.sizes == {(1, "self_attention"): 512, (1, "mlp"): 512, (2, "mlp"): 256}
        elif step == 3:
            assert s.checking and len(s.plan) == 2
            assert set(s.resident) == {(2, "mlp")}
            original_dma = s.plan.keys() - s.resident.keys()
            assert s.checks and all(flag for _, flag in s.checks) != corrupt
            assert (0, "wait") not in s.samples
        elif step == 4 and corrupt:
            # The damaged candidate is retired. Its replacement must not be
            # consumed until the replacement's own shadow round trip passes.
            assert original_dma.isdisjoint(s.plan) and len(s.plan) == 2
            assert s.checking and s.checks and all(flag for _, flag in s.checks)
            assert s.shadow_keys == s.plan.keys() - s.resident.keys()
            assert not s.checked_resident and s.count["resident", "mlp"] == 1
            assert sum(s.count["read", name] for name in first.calls) == 0
        else:
            assert not s.checking and len(s.plan) == 2
            if corrupt:
                assert original_dma.isdisjoint(s.plan)
            assert s.count["resident", "mlp"] == 1
            assert sum(s.count["read", name] for name in first.calls) == 1
        assert sorted(first.calls.values()) == ([1, 2] if step == 4 + int(corrupt) else [2, 2])


@pytest.mark.parametrize("previous_tier", ["absent", "resident", "offload"])
def test_incremental_shadow_preserves_live_prefetch_and_checks_only_changes(copies, monkeypatch, previous_tier):
    from torch.utils.checkpoint import checkpoint

    from relax.backends.megatron.adaptive_offload_plan import Schedule

    blocks = [torch.nn.Sequential() for _ in range(3)]
    for layer in blocks:
        layer.add_module("mlp", torch.nn.SiLU())
    s = _submodules(copies, blocks, monkeypatch)
    stable, changed, kept = keys = [(i, "mlp") for i in range(1, 4)]
    s.step, s.plan, s.resident = 5, {stable: 0, kept: 2}, {kept: 0}
    if previous_tier != "absent":
        s.plan[changed] = 1
    if previous_tier == "resident":
        s.resident[changed] = 256
    s.sizes = dict.fromkeys(keys, 256)
    s.measure = s.slack = s.replay_ms = dict.fromkeys(keys, 1.0)
    s.speeds, s.gaps = [1, 1], [10] * 3
    # Both H2Ds would launch together. The shadow must not clobber the
    # earlier group's prefetched bytes, even if the forward FIFO has retired.
    schedule = Schedule({stable: 0, changed: 1}, {0: 2, 1: 2}, {0: 0, 1: 256})
    monkeypatch.setattr(runtime, "choose_tiers", lambda *args: (schedule, {kept: 0}))
    s.select()
    pending = previous_tier != "offload"
    assert s.shadow_keys == ({changed} if pending else set())
    x = torch.randn(64, requires_grad=True)
    y = expected = x
    for i, layer in enumerate(blocks):
        expected = torch.nn.functional.silu(expected)
        y = s.checkpoint(i, layer, (y,), lambda: checkpoint(layer, y, use_reentrant=True))
    y.sum().backward()
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close(x.grad, torch.autograd.grad(expected.sum(), x)[0])
    assert {k for k, _ in s.checks} == s.shadow_keys
    assert s.count["read", "mlp"] == 2 - int(pending)
    s.advance(6)
    assert not s.checking and not s.shadow_keys and set(s.plan) == set(keys)


def test_incremental_shadow_rejects_missing_resident_check_only(copies, monkeypatch):
    from relax.backends.megatron.adaptive_offload_plan import Schedule

    blocks = [torch.nn.Sequential() for _ in range(2)]
    for layer in blocks:
        layer.add_module("mlp", torch.nn.SiLU())
    s = _submodules(copies, blocks, monkeypatch)
    stable, changed = (1, "mlp"), (2, "mlp")
    s.plan = {stable: 0, changed: 1}
    s.sizes = dict.fromkeys(s.plan, 256)
    s.measure = s.slack = s.replay_ms = dict.fromkeys(s.plan, 1.0)
    s.speeds, s.gaps = [1, 1], [10, 10]
    schedule = Schedule({stable: 0}, {0: 1}, {0: 0})
    monkeypatch.setattr(runtime, "choose_tiers", lambda *args: (schedule, {changed: 0}))
    s.select()
    assert s.shadow_keys == {changed}
    s.finish_shadow()
    assert s.plan == {stable: 0}


@pytest.mark.parametrize("reason", ["oversize", "side_stream", "ring"])
def test_submodule_live_fallback_keeps_gradient_and_retires_at_boundary(copies, monkeypatch, reason):
    block = torch.nn.Sequential()
    block.add_module("self_attention", torch.nn.SiLU())
    s = _submodules(copies, [block], monkeypatch)
    key = (1, "self_attention")
    s.step, s.plan, s.sizes, s.offsets = 4, {key: 0}, {key: 256}, {0: 0}
    s.layout()
    if reason == "side_stream":
        s.compute_stream = object()
    if reason == "ring":
        assert s.pool.take(s.pool.capacity) == 0
    x = torch.randn(65 if reason == "oversize" else 64, requires_grad=True)
    ref = torch.nn.functional.silu(x)
    grad = torch.autograd.grad(ref.sum(), x)[0]
    actual = s.checkpoint(0, block, (x,), lambda: pytest.fail("duplicate forward"))
    actual.sum().backward()
    torch.testing.assert_close(actual, ref)
    torch.testing.assert_close(x.grad, grad)
    assert key in s.plan and key not in s.spec
    s.advance(5)
    assert not s.plan and not s.selected_groups


def test_submodule_offload_detects_mutation_after_snapshot(copies, monkeypatch):
    block = torch.nn.Sequential()
    block.add_module("mlp", torch.nn.SiLU())
    s = _submodules(copies, [block], monkeypatch)
    key = (1, "mlp")
    s.step, s.plan, s.sizes, s.offsets = 4, {key: 0}, {key: 256}, {0: 0}
    s.layout()
    x = torch.randn(64, requires_grad=True)
    y = s.checkpoint(0, block, (x,), lambda: pytest.fail("unexpected replay"))
    assert key in s.spec
    with torch.no_grad():
        x.add_(1)
    with pytest.raises(RuntimeError, match="modified in-place"):
        y.sum().backward()


def test_adapter_and_default_share_calibration_shadow_and_live_gradients(copies, monkeypatch):
    from megatron.core.tensor_parallel import random as tp_random
    from torch.utils.checkpoint import checkpoint

    monkeypatch.setattr(tp_random, "_get_all_rng_states", lambda: (torch.get_rng_state(),))
    monkeypatch.setattr(tp_random, "_set_all_rng_states", torch.set_rng_state)
    monkeypatch.setattr(submodules, "_adapters", {})
    flags = []

    class MLP(torch.nn.Sequential):
        pass

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attention = torch.nn.SiLU()
            self.mlp = MLP(torch.nn.Linear(8, 8), torch.nn.Tanh())

        def _forward_attention(self, x):
            return self.self_attention(x)

        def _forward_mlp(self, x):
            return x + self.mlp(x)

        def forward(self, x):
            return self._forward_mlp(self._forward_attention(x))

    def adapter(module, original, wrap):
        project = wrap("project", module[0])

        def activate(x):
            flags.append(runtime.use_sm_metadata.get())
            return module[1](x)

        act = wrap("act", activate)
        return lambda x: x + act(project(x))

    submodules.register_offload_adapter(MLP, adapter)
    layer = Layer()
    x = torch.randn(8, 8, requires_grad=True)
    params = (x, *layer.parameters())
    expected = layer(x)
    grads = torch.autograd.grad(expected.sum(), params)
    s = _submodules(copies, [layer], monkeypatch)
    attention, project, act = (1, "self_attention"), (1, "mlp.project"), (1, "mlp.act")
    assert set(s.kinds) == {attention, project, act}
    for step in range(5):
        if step == 3:
            # Exercise all three choices within the same checkpoint.
            assert set(s.sizes) == {attention, project, act}
            s.step, s.micro = 3, -1
            s.plan, s.resident, s.offsets = {attention: 0, project: 0}, {attention: 0}, {0: 0}
            s.layout()
            s.shadow_keys, s.checking = set(s.plan), True
            s.selected_groups.clear()
            s.samples.clear()
        else:
            s.advance(step)
        flags.clear()
        for t in params:
            t.grad = None
        y = s.checkpoint(0, layer, (x,), lambda: checkpoint(layer, x, use_reentrant=True))
        y.sum().backward()
        assert flags == [True, True] and not runtime.use_sm_metadata.get()
        torch.testing.assert_close(y, expected)
        for t, grad in zip(params, grads, strict=True):
            torch.testing.assert_close(t.grad, grad)
    assert s.count["read", "mlp.project"] == s.count["resident", "self_attention"] == 1
    assert (1, "mlp") not in s.plan and act not in s.plan
    flags.clear()
    with torch.inference_mode():
        torch.testing.assert_close(layer(x), expected)
    assert not flags


def test_adapter_decline_and_subclasses_use_default_without_partial_registration(copies, monkeypatch):
    monkeypatch.setattr(submodules, "_adapters", {})
    calls = []

    class Other(torch.nn.SiLU):
        pass

    def decline(module, forward, wrap):
        calls.append(module)
        wrap("unused", forward)
        return None

    submodules.register_offload_adapter(torch.nn.SiLU, decline)
    with pytest.raises(ValueError, match="Duplicate offload adapter"):
        submodules.register_offload_adapter(torch.nn.SiLU, decline)
    layer = torch.nn.Sequential()
    layer.add_module("self_attention", Other())
    layer.add_module("mlp", torch.nn.SiLU())
    s = _submodules(copies, [layer], monkeypatch)
    assert calls == [layer.mlp]
    assert set(s.kinds) == {(1, "self_attention"), (1, "mlp")}
    s.start_micro()
    layer(torch.randn(64, requires_grad=True)).sum().backward()
    assert s.sizes == dict.fromkeys(s.kinds, 256)


def test_invalid_adapter_does_not_leave_half_wrapped_layer(copies, monkeypatch):
    monkeypatch.setattr(submodules, "_adapters", {})

    def bad(module, forward, wrap):
        wrap("part", forward)
        return wrap("part", forward)

    submodules.register_offload_adapter(torch.nn.SiLU, bad)
    layer = torch.nn.Sequential()
    layer.add_module("self_attention", torch.nn.Tanh())
    layer.add_module("mlp", torch.nn.SiLU())
    with pytest.raises(ValueError, match="Duplicate offload candidate"):
        _submodules(copies, [layer], monkeypatch)
    assert "forward" not in vars(layer.self_attention) and "forward" not in vars(layer.mlp)


def test_inconsistent_rank_boundaries_exclude_even_matching_sibling(scheduler, monkeypatch):
    s = scheduler
    a, b = (1, "self_attention"), (2, "self_attention")
    s.sizes = {a: MIB, b: MIB}
    s.probe_mib = 1
    for tag in ["d2h", "h2d", ("d2d", 1), a, b]:
        s.samples[tag].append((SimpleNamespace(elapsed_time=lambda end: 1.0), None))

    def gather(row):
        metrics, sizes = row
        peer = dict(metrics)
        peer["boundaries"] = {**metrics["boundaries"], 0: [*metrics["boundaries"][0], "mlp.split"]}
        return [row, (peer, sizes)]

    monkeypatch.setattr(runtime, "_gather", gather)
    s.calibrate()
    assert set(s.measure) == {b}
    assert s.measure[b] == 0 and s.local_gain[b] == 1.0


def test_shared_submodule_keeps_entire_group_native(copies, monkeypatch):
    shared = torch.nn.SiLU()
    layers = [torch.nn.Sequential() for _ in range(2)]
    for layer in layers:
        layer.add_module("self_attention", shared)
        layer.add_module("mlp", torch.nn.Tanh())
    s = _submodules(copies, layers, monkeypatch)
    assert not s.kinds and "forward" not in vars(shared)
    s.step = 4
    x = torch.randn(8, requires_grad=True)
    assert s.checkpoint(0, None, (x,), lambda: x) is x


def test_install_enables_saved_tensors_and_metadata_only_in_adaptive_scope(copies, monkeypatch):
    from torch.utils.checkpoint import checkpoint

    from relax.backends.megatron import (
        adaptive_probe,
        checkpoint_metadata_transfer,
        checkpoint_offload_plan,
        checkpoint_saved_tensors,
    )

    seen = []

    class Probe(torch.nn.SiLU):
        def forward(self, x):
            seen.append(runtime.use_sm_metadata.get())
            return super().forward(x)

    layer = torch.nn.Sequential()
    layer.add_module("mlp", Probe())
    block = torch.nn.Sequential(layer)
    block.layers = [layer]
    block.config = SimpleNamespace(
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
        pipeline_model_parallel_size=1,
        bf16=True,
        fp8=False,
        fp4=False,
        distribute_saved_activations=False,
        cpu_offloading=False,
    )
    args = SimpleNamespace(adaptive_activation_offload=True, activation_gpu_pool_gib=10, checkpoint_offload_mib=1024)
    monkeypatch.setattr(adaptive_probe, "record_gc", lambda step: None)
    monkeypatch.setattr(checkpoint_offload_plan, "_decoder", lambda chunk: chunk)
    monkeypatch.setattr(checkpoint_saved_tensors, "CheckpointActivationOffload", lambda *a, **kw: copies.manager)
    metadata = []
    monkeypatch.setattr(checkpoint_metadata_transfer, "install", lambda device, model: metadata.append(model))
    checkpoint_offload_plan.install(args, 0, 0, [block], None, None)
    plan = block._relax_checkpoint_saved_tensors
    s = plan.manager.adaptive_offload
    s.pool, s.host = copies.pool, copies.host
    s.manager.device = torch.device("cpu")
    s.manager.persistent = set()
    s.manager.is_discarded = lambda tensor: False
    _clock(s, monkeypatch, 0.05)
    x = torch.randn(64, requires_grad=True)
    y, _ = plan.checkpoint(block, 0, layer, (x,), None, lambda: checkpoint(layer, x, use_reentrant=True))
    y.sum().backward()
    assert s.sizes == {(1, "mlp"): 256}
    assert metadata == [block] and seen == [True, True]
    assert not runtime.use_sm_metadata.get()


def test_declined_replay_group_retains_original_kernels(offload_setup, monkeypatch):
    manager, layers = offload_setup
    monkeypatch.setattr(submodules, "_replay_adapters", {})
    installed = []

    def bind(layer, ops):
        ops.bind(layer.self_attention, "forward", ops.wrap("unused", layer.self_attention.forward))
        ops.on_install(lambda: installed.append(ops.index))
        return ops.index == 1

    submodules.register_offload_adapter(type(layers[0]), bind, replay=True)
    s = AdaptiveOffloadRuntime(manager, layers[:2], 10 << 30, width=2)
    assert not s.operator_keys and not installed
    assert s.kinds == {(1, "self_attention"): "self_attention", (2, "self_attention"): "self_attention"}
    assert all("forward" not in vars(layer) for layer in layers[:2])


def test_collective_reservation_and_replay_dependency(copies, monkeypatch):
    monkeypatch.setattr(submodules, "_replay_adapters", {})

    def bind(layer, ops):
        ops.declare("project", collective=True)
        ops.declare("expert", dynamic=True)
        ops.declare("activation", requires="expert")
        return True

    submodules.register_offload_adapter(torch.nn.Identity, bind, replay=True)
    s = _submodules(copies, [torch.nn.Identity()], monkeypatch)
    project, expert, activation = (1, "project"), (1, "expert"), (1, "activation")
    s.sizes = {project: 512, expert: s.pool.capacity, activation: 256}
    s.plan = dict.fromkeys(s.sizes, 0)
    s.offsets = {0: 0}
    s.step = 4
    s.layout()
    s.start_micro()
    assert s.reserve == 512 and not s.selected_groups
    s.finish(expert, False, None, (torch.zeros(s.pool.capacity, dtype=torch.uint8),))
    assert not s.hit(expert)
    with pytest.raises(RuntimeError, match="Missing planned collective"):
        s.hit(project)
    data = torch.arange(128.0)
    s.finish(project, False, None, (data,))
    assert s.hit(project)
    s.transfer(0)
    torch.testing.assert_close(s.read(project)[0], data)
    s.plan.pop(expert)
    s.layout()
    assert activation not in s.plan


def test_replay_differing_collective_sizes_are_rejected(copies, monkeypatch):
    monkeypatch.setattr(submodules, "_replay_adapters", {})

    def bind(layer, ops):
        ops.declare("projection", collective=True)
        ops.declare("expert", dynamic=True)
        return True

    submodules.register_offload_adapter(torch.nn.Identity, bind, replay=True)
    s = _submodules(copies, [torch.nn.Identity()], monkeypatch)
    projection, expert = (1, "projection"), (1, "expert")
    s.sizes = {projection: 256, expert: 256}
    s.probe_mib = 1
    for tag in ["d2h", "h2d", ("d2d", 1), projection, expert]:
        s.samples[tag].append((SimpleNamespace(elapsed_time=lambda end: 1.0), None))
    monkeypatch.setattr(runtime, "_gather", lambda row: [row, (row[0], {projection: 512, expert: 512})])
    s.calibrate()
    assert projection not in s.measure and s.sizes[expert] == 512 and expert in s.measure


def test_replay_dependencies_cannot_outlive_a_missing_ancestor(copies, monkeypatch):
    monkeypatch.setattr(submodules, "_replay_adapters", {})

    def bind(layer, ops):
        with pytest.raises(ValueError, match="Declare"):
            ops.declare("a", requires="b")
        ops.declare("a")
        ops.declare("b", requires="a")
        ops.declare("c", requires="b")
        return True

    submodules.register_offload_adapter(torch.nn.Identity, bind, replay=True)
    s = _submodules(copies, [torch.nn.Identity()], monkeypatch)
    s.plan = {(1, "c"): 0, (1, "b"): 0}
    s.layout()
    assert not s.plan


def test_operator_shadow_handles_output_count_change(copies, monkeypatch):
    monkeypatch.setattr(submodules, "_replay_adapters", {})

    def bind(layer, ops):
        ops.declare("core")
        return True

    submodules.register_offload_adapter(torch.nn.Identity, bind, replay=True)
    s = _submodules(copies, [torch.nn.Identity()], monkeypatch)
    key = (1, "core")
    s.step, s.plan, s.resident, s.sizes = 3, {key: 0}, {key: 0}, {key: 256}
    s.checking, s.shadow_keys = True, {key}
    s.start_micro()
    t = torch.arange(4)
    s.finish(key, False, None, (t,))
    s.finish(key, True, None, (t, t))
    s.finish_shadow()
    assert key not in s.plan


@pytest.mark.parametrize("flag", ["_relax_moe_reuse", "_relax_retain_activations"])
def test_existing_megatron_replay_keeps_its_native_forward(copies, monkeypatch, flag):
    layer = torch.nn.Sequential()
    layer.add_module("mlp", torch.nn.SiLU())
    layer.config = SimpleNamespace(**{flag: True})
    s = _submodules(copies, [layer], monkeypatch)
    assert not s.kinds and "forward" not in vars(layer.mlp)
    s.step = 4
    x = torch.randn(4)
    calls = []
    out = s.checkpoint(0, layer, (x,), lambda: calls.append(True) or layer(x))
    assert calls == [True]
    torch.testing.assert_close(out, torch.nn.functional.silu(x))
