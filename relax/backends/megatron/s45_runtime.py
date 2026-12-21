# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""S50.

Single active PP1 microbatch, one checkpoint per layer. All sizes in MiB, times
in ms.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from contextvars import ContextVar
from functools import wraps
from statistics import median

import torch

from relax.backends.megatron.s1_pool import Pool
from relax.backends.megatron.s1_runtime import Adaptive, _gather
from relax.utils.logging_utils import get_logger


log = get_logger(__name__)
MIB = 1 << 20
# Trace caps exclude input AG and EP notifications. Each projection is a distinct boundary.
OPS = {
    "core": (128.5, 33.027),
    "qout": (32, 1.544),
    "gout": (32, 1.362),
    "router": (8, 0.342),
    "combine": (32, 1.194),
    "qin": (144, 2.236),
    "gin": (193, 2.970),
}
SCOPE = ContextVar("s44_layer", default=None)
LINEAR = ContextVar("s44_te", default=None)


def select(costs, windows, speeds, host, slot, blocked):
    order = sorted(costs, key=lambda key: -costs[key] / OPS[key[1]][0])
    plan = {}
    usage = Counter()
    total = 0
    for layer, name in order:
        key = (layer, name)
        w = layer // 4
        if key in blocked or w >= 10 or not costs[key]:
            continue
        size = int(OPS[name][0] * MIB)
        new = usage[w] + size
        # Both directions must fit. The backward interval is the measured core backward only.
        if new * 1.1 > slot or (total + size) * 1.1 > host * 0.9:
            continue
        if any(new / MIB * speed > 0.8 * window for speed, window in zip(speeds, windows[w], strict=True)):
            continue
        plan[key] = w
        usage[w] = new
        total += size
    return plan


def install_hooks():
    from megatron.core.transformer.moe import fused_a2a, moe_utils
    from transformer_engine.pytorch.module import linear

    from relax.models.qwen3_8.ops import qsa_triton_v2 as qsa

    gemm, rs = linear.general_gemm, linear.reduce_scatter_along_first_dim

    gather = linear.gather_along_first_dim

    def gather_call(inp, group, *args, **kwargs):
        hit = LINEAR.get()
        if hit is None or not hit[4]:
            return gather(inp, group, *args, **kwargs)
        # BF16 TP column replay only. TE saves the original shard for backward,
        # and clears the temporary gathered buffer immediately after the skipped GEMM.
        if args or kwargs.get("quantizer") is not None or inp.dtype != torch.bfloat16 or hit[3] or hit[1]:
            raise RuntimeError("Unexpected TE input gather during cached column replay")
        hit[3] = True
        return inp.new_empty(0), None

    linear.gather_along_first_dim = gather_call

    def gemm_call(*args, **kwargs):
        hit = LINEAR.get()
        if hit is None:
            return gemm(*args, **kwargs)
        assert not hit[1] and kwargs.get("ub") is None and kwargs.get("bias") is None
        hit[1] = True
        if hit[4] and (not hit[3] or args[1].numel() != 0):
            raise RuntimeError("Cached column GEMM requires skipped all-gather")
        return hit[0], None, None, None

    def rs_call(x, *args, **kwargs):
        hit = LINEAR.get()
        if hit is None:
            return rs(x, *args, **kwargs)
        assert hit[1] and not hit[2] and x is hit[0]
        hit[2] = True
        return x, None

    linear.general_gemm = gemm_call
    linear.reduce_scatter_along_first_dim = rs_call
    gate = moe_utils.RouterGatingLinearFunction
    orig_gate = gate.forward
    combine = fused_a2a.FusedCombine
    orig_combine = combine.forward

    def router(ctx, inp, weight, bias, router_dtype):
        scope = SCOPE.get()
        if scope is None:
            return orig_gate(ctx, inp, weight, bias, router_dtype)
        runner, layer, replay = scope
        key = (layer, "router")
        if replay and runner.hit(key):
            ctx.save_for_backward(inp, weight, bias)
            ctx.router_dtype, ctx.input_dtype, ctx.weight_dtype = router_dtype, inp.dtype, weight.dtype
            return runner.read(key)[0].view(*inp.shape[:-1], weight.size(0))
        timer = runner.timer(key, replay)
        y = orig_gate(ctx, inp, weight, bias, router_dtype)
        runner.finish(key, replay, timer, (y,))
        return y

    def combine_call(ctx, x, group, handle, async_finish=False, allocate_on_comm_stream=False):
        scope = SCOPE.get()
        if scope:
            runner, layer, replay = scope
            key = (layer, "combine")
            if replay and runner.hit(key):
                ctx.handle, ctx.group = handle, group
                ctx.async_finish, ctx.allocate_on_comm_stream = async_finish, allocate_on_comm_stream
                return runner.read(key)[0], None
            timer = runner.timer(key, replay)
        out = orig_combine(ctx, x, group, handle, async_finish, allocate_on_comm_stream)
        if scope:
            runner.finish(key, replay, timer, (out[0],))
        return out

    gate.forward = staticmethod(router)
    combine.forward = staticmethod(combine_call)
    native_fwd, native_bwd = qsa._Attention.forward, qsa._Attention.backward

    def attn(ctx, q, k, v, selection, plan, query_ids, scale, config, save_residual):
        scope = SCOPE.get()
        args = selection, plan, query_ids, scale, config
        if not scope:
            return native_fwd(ctx, q, k, v, *args, save_residual)
        runner, layer, replay = scope
        key = (layer, "core")
        w = layer // 4 - 1
        if getattr(getattr(runner, "full", None), "split", None) is not None:
            ctx.s44 = runner, w
            runner.transfer(w, False)
            return native_fwd(ctx, q, k, v, *args, save_residual)
        if replay:
            ctx.s44 = runner, w
            if runner.hit(key):
                out, residual, lse = runner.read(key)
                ctx.save_for_backward(q, k, v, out, residual, lse)
                ctx.args = args
                return out
        timer = runner.timer(key, replay)
        if not replay:
            runner.transfer(w, False)
            timer = runner.timer(("fwd", w), True)
        # During calibration measure the same O, residual and LSE as the cached path.
        if key not in runner.plan and not (replay and timer is not None):
            out = native_fwd(ctx, q, k, v, *args, save_residual)
            if timer:
                timer.record()
            return out
        out = torch.empty_like(q)
        lse = torch.empty((q.shape[1], q.shape[0]), device=q.device, dtype=torch.float32)
        residual = torch.empty_like(q)
        qsa.launch("fwd", q, k, v, *args, out=out, lse=lse, out_residual=residual)
        ctx.save_for_backward(q, k, v, out, residual, lse)
        ctx.args = args
        runner.finish(key, replay, timer, (out, residual, lse))
        return out

    def backward(ctx, do):
        if not hasattr(ctx, "s44"):
            return native_bwd(ctx, do)
        runner, w = ctx.s44
        runner.transfer(w, True)
        timer = runner.timer(("bwd", w), True)
        result = native_bwd(ctx, do)
        if timer:
            timer.record()
        return result

    qsa._Attention.forward = staticmethod(attn)
    qsa._Attention.backward = staticmethod(backward)


class Fine:
    def __init__(self, manager, layers, capacity):
        self.manager = manager
        self.step, self.micro = 0, -1
        self.selected = set(range(40))
        self.samples = defaultdict(list)
        self.missed = set()
        full_bytes = 2048 * MIB
        if capacity < full_bytes:
            raise ValueError("Insufficient PP1 calibration pool")
        self.cap = capacity
        self.slot = full_bytes // 2
        self.window_limit = int(self.slot / 1.1)
        self.whole_hits = Counter()
        self.checked = set()
        self.checking = False
        self.host_lease = None
        self.host = manager.arena.pool
        self.plan, self.spec, self.groups = {}, {}, {}
        self.ready, self.written, self.fences = {}, {}, {}
        self.blocked, self.count, self.checks = set(), Counter(), []
        self.measure = {}
        self.sizes = {}
        self.expected = {}
        assert len(layers) == 40
        install_hooks()
        for n, layer in enumerate(layers, 1):
            layer._forward_attention = self.scope(layer._forward_attention, n)
            layer._forward_mlp = self.scope(layer._forward_mlp, n)
            att = layer.self_attention
            attrs = (
                (("qin", "linear_qkv"), ("qout", "linear_proj"))
                if not n % 4
                else (("gin", "in_proj"), ("gout", "out_proj"))
            )
            for name, attr in attrs:
                mod = getattr(att, attr)
                mod.forward = self.project(mod.forward, (n, name))
        self.full = Adaptive(manager, layers, full_bytes)
        self.pool = self.full.pool
        self.full.probe_kinds = [k if k == "QSA" else "skip" for k in self.full.probe_kinds]
        log.info("S45_POOL cap=%s allocated=%s pinned=%s", capacity, self.pool.buffer.nbytes, self.host.nbytes)

    def scope(self, fn, layer):
        @wraps(fn)
        def call(*args, **kwargs):
            token = SCOPE.set((self, layer, torch.is_grad_enabled()))
            try:
                return fn(*args, **kwargs)
            finally:
                SCOPE.reset(token)

        return call

    def project(self, fn, key):
        @wraps(fn)
        def call(*args, **kwargs):
            scope = SCOPE.get()
            if not scope:
                return fn(*args, **kwargs)
            replay = scope[2]
            if replay and self.hit(key):
                hit = [self.read(key)[0], False, False, False, key[1] in ("gin", "qin")]
                token = LINEAR.set(hit)
                try:
                    result = fn(*args, **kwargs)
                finally:
                    LINEAR.reset(token)
                if not hit[1] or hit[2] != key[1].endswith("out") or hit[3] != hit[4]:
                    raise RuntimeError(f"S45 TE replay mismatch {key} {hit[1:]}")
                return result
            timer = self.timer(key, replay)
            result = fn(*args, **kwargs)
            self.finish(key, replay, timer, (result[0] if isinstance(result, tuple) else result,))
            return result

        return call

    def timer(self, key, enabled):
        if not enabled or self.step not in (1, 2) or self.micro > 3:
            return None
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        self.samples[key].append((a, b))
        return b

    def hit(self, key):
        return key in self.plan and not self.shadow

    @property
    def shadow(self):
        return getattr(self, "checking", False)

    def finish(self, key, replay, timer, tensors):
        if timer is not None:
            timer.record()
            if key[1] in OPS:
                self.sizes[key] = sum(x.nbytes for x in tensors)
        if key not in self.plan:
            return
        if replay:
            if self.shadow:
                for new, old in zip(tensors, self.read(key), strict=True):
                    self.checks.append((key, torch.all(new == old)))
            return
        w = self.plan[key]
        offset = self.locations[key]
        if sum(t.nbytes for t in tensors) != int(OPS[key[1]][0] * MIB):
            raise RuntimeError(f"S45 unexpected shape {key}: {[x.shape for x in tensors]}")
        if w not in self.groups:
            for ev in self.fences.pop(w % 2, []):
                torch.cuda.current_stream().wait_event(ev)
            self.groups[w] = []
        items = []
        for x in tensors:
            view = torch.empty(0, device=x.device, dtype=x.dtype).set_(
                self.pool.buffer.untyped_storage(), (self.slot * (w % 2) + offset) // x.element_size(), x.shape
            )
            view.copy_(x.detach())
            items.append(view)
            offset += x.nbytes
        self.spec[key] = items
        self.count["save", key[1]] += 1
        self.groups[w].append(key)

    def read(self, key):
        w = self.plan[key]
        if w not in self.consumed:
            event = self.ready[w]
            stream = torch.cuda.current_stream()
            start = stream.record_event(torch.cuda.Event(enable_timing=True))
            stream.wait_event(event)
            end = stream.record_event(torch.cuda.Event(enable_timing=True))
            self.samples[w, "wait"].append((start, end))
            self.consumed.add(w)
        self.count["read", key[1]] += 1
        return self.spec[key]

    def transfer(self, w, reload):
        if self.step < 3 or w not in self.used:
            return
        n = self.used[w]
        begin = self.host_start[w]
        gpu = self.pool.buffer.narrow(0, (w % 2) * self.slot, n)
        cpu = self.host.narrow(0, begin, n)
        stream = self.manager.h2d if reload else self.manager.d2h
        stream.wait_stream(torch.cuda.current_stream())
        if reload:
            stream.wait_event(self.written[w])
        elif len(self.groups.get(w, [])) != self.required[w]:
            raise RuntimeError(f"S45 incomplete group {w}: {self.groups.get(w)}")
        with torch.cuda.stream(stream):
            start = stream.record_event(torch.cuda.Event(enable_timing=True))
            if reload:
                gpu.copy_(cpu, non_blocking=True)
                self.ready[w] = stream.record_event()
            else:
                cpu.copy_(gpu, non_blocking=True)
                self.written[w] = stream.record_event()
                self.fences[w % 2] = [self.written[w]]
            end = stream.record_event(torch.cuda.Event(enable_timing=True))
            self.samples[w, "h2d" if reload else "d2h"].append((start, end))
        self.manager.stats["h2d_bytes" if reload else "d2h_bytes"] += n

    def joint(self, preview=False):
        from relax.backends.megatron.s45_plan import choose

        m = self.full
        policy = m.policy
        costs = {
            k: (int(OPS[k[1]][0] * MIB), ms)
            for k, ms in self.measure.items()
            if (preview or k in self.checked) and k not in self.blocked
        }
        full_candidates = set()
        for i, row in enumerate(policy.rows):
            if row.kind != "QSA" or i in policy.blocked or row.score <= 0:
                continue
            if policy.fits(full_candidates | {i}):
                full_candidates.add(i)
                costs[i // 2 + 1, "whole"] = (row.size, row.gain)
        limits = [
            min(self.window_limit, *(int(0.85 * t * MIB / s) for t, s in zip(pair, self.speeds, strict=True)))
            for pair in self.windows
        ]
        chosen, gain, bids = choose(costs, limits, int(self.manager.arena.pool.nbytes * 0.9 / 1.1))
        whole = {2 * (n - 1) for n, op in chosen if op == "whole"}
        if preview:
            return {k: k[0] // 4 for k in sorted(chosen) if k[1] != "whole"}
        if not policy.fits(whole):
            raise RuntimeError("S45 whole-layer placement infeasible")
        policy.active = whole.copy()
        m.selected = whole.copy()
        self.plan = {k: k[0] // 4 for k in sorted(chosen) if k[1] != "whole"}
        log.info(
            "S45_JOINT step=%s whole=%s window_bytes=%s gain_ms=%.3f qsa_bids=%s",
            self.step + 1,
            [i // 2 + 1 for i in sorted(whole)],
            limits,
            gain,
            bids,
        )
        # Keep the shared pinned allocation disjoint. No candidate growth after admission.
        self.blocked.update(self.measure.keys() - self.plan.keys())
        policy.blocked.update(set(range(len(policy.rows))) - whole)
        if whole and self.plan and self.pool is m.pool:
            occupied = Counter()
            for k, w in self.plan.items():
                occupied[w] += costs[k][0]
            slot = (max(occupied.values()) + MIB - 1) // MIB * MIB
            if 2 * slot + m.pool.capacity > self.cap:
                raise RuntimeError("Joint workspace exceeds hard GPU cap")
            self.pool = Pool(2 * slot, self.manager.device)
            self.slot = slot
        total = m.pool.capacity + (self.pool.capacity if self.pool is not m.pool else 0)
        log.info("S47_POOL step=%d live=%s shared=%s", self.step + 1, total, self.pool is m.pool)
        size = sum(costs[k][0] for k in self.plan)
        if self.host_lease is None and size:
            arena = self.manager.arena
            arena.collect()
            self.host_lease = arena.acquire(size, torch.uint8)
            if self.host_lease is None:
                raise RuntimeError("S45 pinned arena still busy")
            self.host = self.host_lease.host
        if size > self.host.nbytes:
            raise RuntimeError("S45 fine cache exceeds reservation")

    def schedule(self):
        if getattr(self, "checking", False):
            self.full.selected = set()
            self.full.policy.active = set()
            self.plan = self.joint(preview=True) if self.micro < 0 else {}
            if not self.plan:
                self.checking = False
        if hasattr(self, "full"):
            if not self.checking:
                self.joint()
        else:
            self.plan = select(self.measure, self.windows, self.speeds, self.host.nbytes, self.slot, self.blocked)
        self.locations, self.used = {}, Counter()
        self.required = Counter(self.plan.values())
        for key, w in self.plan.items():
            self.locations[key] = self.used[w]
            self.used[w] += int(OPS[key[1]][0] * MIB)
        self.host_start = {w: sum(v for i, v in self.used.items() if i < w) for w in self.used}
        self.expected = Counter(k for _, k in self.plan)
        log.info(
            "S45_PLAN step=%d counts=%s bytes=%s layers=%s",
            self.step + 1,
            dict(self.expected),
            dict(self.used),
            sorted(self.plan),
        )

    def run(self, start, forward, inputs, previous, native):

        if not start:
            if self.checking and self.checks:
                flags = torch.stack([v for _, v in self.checks]).tolist()
                errors = [k for (k, _), good in zip(self.checks, flags, strict=True) if not good]
                self.checked.update(k for k, _ in self.checks)
                if not self.plan.keys() <= self.checked:
                    raise RuntimeError("Unverified S45 operator in shadow")
                bad = set().union(*_gather(errors))
                log.info("S45_SHADOW checked=%s mismatch=%s", len(flags), sorted(bad))
                self.checks.clear()
                self.blocked.update(bad)
                self.schedule()
            self.micro += 1
            self.consumed, self.groups, self.spec, self.ready = set(), {}, {}, {}
        before = self.manager.stats["executed_chunks"]
        result = self.full.run(start, forward, inputs, previous, native)
        if self.manager.stats["executed_chunks"] > before:
            self.whole_hits[start + 1] += 1
        return result

    def report(self):
        log.info(
            "S45_WHOLE_HITS step=%s hits=%s missed=%s", self.step + 1, dict(self.whole_hits), sorted(self.full.missed)
        )

        vals = {}
        for key, events in self.samples.items():
            if events and all(end.query() for _, end in events):
                vals[key] = [a.elapsed_time(b) for a, b in events]
        waits = {w: max(ts) for (w, tag), ts in vals.items() if tag == "wait"}
        times = {
            tag: round(sum(sum(ts) for (_, t), ts in vals.items() if t == tag), 4) for tag in ("d2h", "h2d", "wait")
        }
        log.info(
            "S45_ACTUAL step=%d micro=%d counts=%s dma_ms=%s peak_wait_ms=%s",
            self.step + 1,
            self.micro + 1,
            dict(self.count),
            times,
            waits,
        )
        return waits

    def advance(self, step):
        if self.step == step:
            return
        self.full.advance(step)
        if step < 3:
            self.step, self.micro = step, -1
            return
        for events in self.samples.values():
            if events and not events[-1][1].query():
                events[-1][1].synchronize()
        if step == 3:
            metrics = {k: median(a.elapsed_time(b) for a, b in pairs) for k, pairs in self.samples.items() if pairs}
            peers = _gather((metrics, self.sizes))

            def common(key):
                return min(m.get(key, 0) for m, _ in peers)

            self.windows = [(common(("fwd", w)), common(("bwd", w))) for w in range(10)]
            probes = [r for r in self.full.policy.rows if r.kind == "QSA" and r.size and r.d2h and r.h2d]
            if not probes:
                raise RuntimeError("S45 missing whole QSA calibration")
            self.speeds = [max(getattr(c, t) * MIB / c.size for c in probes) for t in ("d2h", "h2d")]
            for key in sorted(self.sizes):
                size, ceiling = OPS[key[1]]
                if all(s.get(key) == int(size * MIB) for _, s in peers):
                    value = min(ceiling, common(key))
                    # Charge at least the cost of reading and writing the GPU pack buffer.
                    value -= 2 * size / 2500
                    if value > 0.05 * size * sum(self.speeds):
                        self.measure[key] = value
            log.info("S45_CALIB speeds=%s windows=%s sizes=%s", self.speeds, self.windows, self.sizes)
            if not any(k[1] == "core" for k in self.measure):
                raise RuntimeError("Missing S45 QSA core calibration")
            # GDN row projection and its sibling MoE were not replay-exact.
            self.blocked.update(k for k in self.measure if k[0] % 4 and k[1] in ("gout", "router", "combine"))
            if self.pool.active or any(not e.query() for _, _, e in self.pool.fences):
                if self.cap < 2 * self.pool.capacity:
                    raise RuntimeError("Calibration lease still live")
                self.pool = Pool(self.pool.capacity, self.manager.device)
                log.warning("S47 separate workspace required for pending calibration leases")
            self.checking = True
        else:
            waits = self.report()
            slow = {w for w, v in waits.items() if v > 0.1}
            for w in sorted(set().union(*_gather(slow))):
                candidates = [k for k, i in self.plan.items() if i == w]
                if candidates:
                    self.blocked.add(min(candidates, key=lambda k: self.measure[k] / OPS[k[1]][0]))
        self.step, self.micro = step, -1
        self.samples.clear()
        self.count.clear()
        self.whole_hits.clear()
        self.schedule()
