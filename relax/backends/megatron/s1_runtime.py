# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Three calibration steps, then reversible segment offload for PP1 SFT."""

from __future__ import annotations

import weakref
from collections import defaultdict
from collections.abc import Callable
from contextlib import ExitStack
from functools import wraps
from statistics import median
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from relax.backends.megatron.checkpoint_saved_tensors import _Capture, _unpack
from relax.backends.megatron.s1_policy import Cost, Policy, combine, probe_filter, probe_segments
from relax.backends.megatron.s1_pool import Lease, Pool
from relax.utils.distributed_utils import get_gloo_group
from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)


def _gather(value: Any) -> list:
    if not dist.is_initialized():
        return [value]
    group = get_gloo_group()
    data = [None] * dist.get_world_size(group)
    dist.all_gather_object(data, value, group=group)
    return data


def _checkpoint_part(layer: nn.Module, part: Callable, args: tuple, kwargs: dict, attention: bool) -> Any:
    from megatron.core import tensor_parallel

    # Only hidden_states is differentiable in this decoder-only BF16 path.
    if kwargs.get("context") is not None or kwargs.get("inference_context") is not None:
        raise ValueError("S1 supports decoder-only training")
    options = dict(kwargs)
    if args:
        hidden, *other = args
    else:
        hidden, other = options.pop("hidden_states"), []
    ple = getattr(layer, "per_layer_embedding", None) if attention else None
    state = ple.capture_checkpoint_state() if ple is not None else None

    def run(x: torch.Tensor) -> Any:
        with ExitStack() as stack:
            if ple is not None:
                stack.callback(ple.restore_checkpoint_state, ple.capture_checkpoint_state())
                ple.restore_checkpoint_state(state)
            return part(x, *other, **options)

    return tensor_parallel.checkpoint(run, False, hidden)


class Adaptive:
    def __init__(self, manager: Any, layers: list[nn.Module], capacity: int) -> None:
        self.manager = manager
        self.layers = layers
        self.pool = Pool(capacity, manager.device)
        self.step = 0
        self.micro = -1
        self.probe_micros = 0
        self.policy = None
        self.selected = set()
        self.missed = set()
        self.samples = defaultdict(list)
        self.sizes = defaultdict(int)
        self.kinds = []
        self.split = None
        self.handle = None
        self.pending_write = None
        self.probe_idx = None
        self.probe_end = None
        self.submit_on_projection = False
        for layer in layers:
            attn = {c.__name__ for c in type(layer.self_attention).__mro__}
            kind = "QSA" if "QwenSparseSelfAttention" in attn else "GDN" if "GatedDeltaNet" in attn else "skip"
            if kind == "QSA":
                module = layer.self_attention
                if callable(getattr(module, "get_query_key_value_tensors", None)):
                    module.get_query_key_value_tensors = self.compact_views(module.get_query_key_value_tensors)
            self.kinds.extend([kind, "MoE" if getattr(layer.mlp, "router", None) is not None else "skip"])
            layer._forward_attention = self.wrap(layer, layer._forward_attention, len(self.kinds) - 2)
            layer._forward_mlp = self.wrap(layer, layer._forward_mlp, len(self.kinds) - 1)
        if "QSA" not in self.kinds or "GDN" not in self.kinds or "MoE" not in self.kinds:
            raise ValueError(f"Unexpected S1 decoder modules: {self.kinds}")
        # PLE runs inside _forward_attention. Saving that composite segment can exceed
        # a lease during probing. Keep timing the window and allow the sibling MoE.
        self.probe_kinds = self.kinds.copy()
        self.replay_bytes = [0] * len(self.kinds)
        for index, layer in enumerate(layers):
            if getattr(layer, "per_layer_embedding", None) is not None:
                self.probe_kinds[2 * index] = "skip"
        logger.info("S1_POOL bytes=%d candidates=%s", capacity, self.kinds)

    def submit_pending(self) -> None:
        self.pending_write.submit_staged()
        self.pending_write = None
        self.submit_on_projection = False

    def compact_views(self, project: Callable) -> Callable:
        # Fused QSA already materializes V. Compact the gate before it is saved for backward.
        @wraps(project)
        def call(*args, **kwargs):
            out = project(*args, **kwargs)
            # The next QSA may itself use checkpointing, with gradients disabled here.
            if getattr(self, "submit_on_projection", False):
                self.submit_pending()
                self.manager.stats["post_qkv_chunks"] += 1
            elif getattr(self, "probe_idx", None) is not None and self.probe_end is None:
                self.probe_end = self.begin(self.probe_idx, "post_qkv")
            measuring = self.step == 0 and self.micro == 0
            if self.split is None and not measuring:
                return out
            if not torch.is_grad_enabled() or not isinstance(out, tuple) or len(out) != 4:
                return out
            q, k, v, gate = out
            if self.step == 1 and self.micro == 1 and (not dist.is_initialized() or dist.get_rank() == 0):
                sizes = [(t.untyped_storage().nbytes(), t.nbytes, t.is_contiguous()) for t in out]
                logger.info("S8_VG layer=%d layout=%s", self.split // 2 + 1, sizes)
            return q, k, v, gate.contiguous()

        return call

    def begin(self, idx: int, tag: str, stream: Any = None) -> torch.cuda.Event:
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(stream)
        self.samples[idx, tag].append((start, end))
        return end

    def wrap(self, layer: nn.Module, func: Callable, idx: int) -> Callable:
        @wraps(func)
        def call(*args: Any, **kwargs: Any) -> Any:
            if not layer.training:
                return func(*args, **kwargs)
            if self.split is not None:
                if idx == self.split:
                    result = func(*args, **kwargs)
                else:
                    result = _checkpoint_part(layer, func, args, kwargs, idx % 2 == 0)
                # Even when saving MoE, prefetch only after its backward has been enqueued.
                if idx % 2 == 0:
                    hidden = result[0] if isinstance(result, (tuple, list)) else result
                    previous = self.handle
                    if previous is not None and hidden.requires_grad:
                        # At the attention output gradient, this layer's MoE backward has been enqueued.
                        # Gate only the copy stream so it cannot race ahead into expert communication.
                        def prefetch(grad: torch.Tensor) -> None:
                            group = previous()
                            if group is not None and group.ready is None:
                                group.manager.h2d.wait_stream(torch.cuda.current_stream(grad.device))
                                group.reload()

                        hidden.register_hook(prefetch)
                return result
            # Observe one natural backward replay, without reserving memory or starting a transfer.
            if self.step == 0 and self.micro == 0 and torch.is_grad_enabled() and self.probe_kinds[idx] != "skip":
                capture = _Capture(self.manager, None)
                with torch.autograd.graph.saved_tensors_hooks(capture.pack, _unpack):
                    result = func(*args, **kwargs)
                if idx % 2 == 0:
                    # The sibling MLP checkpoint also saves the attention output as its input.
                    capture.pack(result[0] if isinstance(result, tuple) else result)
                self.replay_bytes[idx] = capture.group.flush(measure_only=True) or 0
                return result
            if self.step not in (1, 2):
                return func(*args, **kwargs)
            end = self.begin(idx, "replay" if torch.is_grad_enabled() else "forward")
            if self.kinds[idx] == "QSA" and not torch.is_grad_enabled():
                self.probe_idx = idx
            result = func(*args, **kwargs)
            if self.probe_idx == idx:
                if self.probe_end is not None:
                    self.probe_end.record()
                    self.probe_end = None
                self.probe_idx = None
            end.record()
            return result

        return call

    def save(self, idx: int, func: Callable, args: tuple, kwargs: dict) -> Any:
        capture = _Capture(self.manager, None)
        group = capture.group
        group.probe = self
        group.sample = idx
        group.slot = Lease(self.pool)
        group.resident = False
        if self.policy is not None and self.policy.can_stage(idx):
            group.staged = []
        end = self.begin(idx, "save") if self.policy is None else None
        if self.step == 1 and self.micro == 1 and (not dist.is_initialized() or dist.get_rank() == 0):

            def pack(t):
                if t.layout == torch.strided and t.is_cuda and t.untyped_storage().nbytes() >= 512 << 20:
                    logger.info(
                        "S8_PACK size=%d base=%d shape=%s stride=%s",
                        t.nbytes,
                        t.untyped_storage().nbytes(),
                        tuple(t.shape),
                        t.stride(),
                    )
                return capture.pack(t)
        else:
            pack = capture.pack
        with torch.autograd.graph.saved_tensors_hooks(pack, _unpack):
            result = func(*args, **kwargs)
        if self.submit_on_projection:
            self.submit_pending()
        group.flush()
        if end is not None:
            end.record()
        if not group.slabs:
            self.missed.add(idx)
            return result
        self.sizes[idx] = max(self.sizes[idx], group.slot_used)
        if getattr(group, "staged", None):
            group.packed = torch.cuda.current_stream(self.manager.device).record_event()
            self.pending_write = group
            self.manager.stats["staged_chunks"] += 1
        else:
            group.slot.written(group.written)
        self.manager.stats["executed_chunks"] += 1
        self.handle = weakref.ref(group)
        return result

    def run(self, start: int, forward: Callable, inputs: tuple, previous: Any, native: Callable) -> tuple:
        from megatron.core.transformer.moe.moe_utils import checkpoint_sorted_topk

        if self.pending_write is not None and (self.kinds[2 * start] == "QSA" or start == len(self.layers) - 1):
            if self.kinds[2 * start] == "QSA" and self.policy.can_stage(self.pending_write.sample, after_qkv=True):
                self.submit_on_projection = True
            else:
                self.submit_pending()
        if start == 0:
            self.micro += 1
            if self.policy is None:
                self.selected = probe_segments(self.probe_kinds, self.probe_micros, self.step, self.micro)
        idx = next((i for i in (2 * start, 2 * start + 1) if i in self.selected), None)
        # Match attention's saved graph while measuring. Keep the conservative full MoE estimate
        # because its preceding checkpoint boundary is outside the measured MLP call.
        measure_attention = self.step == 0 and self.micro == 0 and self.probe_kinds[2 * start] != "skip"
        for offset, attr in enumerate(("self_attention_hyper_connection", "mlp_hyper_connection")):
            mix = getattr(self.layers[start], attr, None)
            if hasattr(mix, "_relax_recompute_mix"):
                mix._relax_recompute_mix = idx == 2 * start + offset or (measure_attention and offset == 0)
        self.handle = previous
        token = checkpoint_sorted_topk.set(True)
        try:
            if idx is None:
                result = native()
                if self.submit_on_projection:
                    self.submit_pending()
            else:
                self.split = idx
                # Save the split boundary and selected module in a single lease.
                result = self.save(idx, forward, inputs, {})
        finally:
            self.split = None
            checkpoint_sorted_topk.reset(token)
        hidden = result[0] if isinstance(result, (tuple, list)) else result
        if start == len(self.layers) - 1:
            self.manager.prefetch_after(hidden, self.handle)
        if self.step in (1, 2) and idx is None and inputs[0].requires_grad and hidden.requires_grad:
            # Measure the complete layer backward span, including replay, on untouched layers.
            starts = []

            def enter(grad: torch.Tensor) -> None:
                starts.append(self.begin(2 * start, "backward"))

            def leave(grad: torch.Tensor) -> None:
                if starts:
                    starts.pop().record()

            hidden.register_hook(enter)
            inputs[0].register_hook(leave)
        return result, self.handle

    def costs(self, timings: dict) -> list[Cost]:
        def typical(tag: str) -> float:
            return median(timings.get((i, tag)) or [0.0])

        rows = []
        for i, kind in enumerate(self.kinds):
            fwd = typical("forward")
            # save() times the entire layer, including the checkpointed sibling.
            reference = fwd + median(timings.get((i ^ 1, "forward")) or [0.0])
            # Only the first microbatch is repeated. Use its warm save time, keeping all transfer probes.
            saves = timings.get((i, "save")) or [0.0]
            if len(saves) == 2 and (not dist.is_initialized() or dist.get_rank() == 0):
                logger.info("S1_REPROBE layer=%d kind=%s save_ms=%s", i // 2 + 1, kind, saves)
            rows.append(
                Cost(
                    kind,
                    self.sizes[i],
                    fwd,
                    typical("backward"),
                    typical("replay"),
                    max(0.0, saves[-1] - reference),
                    typical("d2h"),
                    typical("h2d"),
                    typical("post_qkv"),
                )
            )
        return rows

    def advance(self, step: int) -> None:
        if self.step == step:
            return
        if step == 1:
            self.probe_micros = self.micro + 1
            peers = _gather(self.replay_bytes)
            self.replay_bytes = [max(group) if all(group) else 0 for group in zip(*peers, strict=True)]
            self.probe_kinds = probe_filter(self.probe_kinds, self.replay_bytes, self.pool.capacity)
            if not dist.is_initialized() or dist.get_rank() == 0:
                logger.info("S1_REPLAY_BYTES %s", self.replay_bytes)
                logger.info("S1_PROBE_KINDS %s", self.probe_kinds)
        self.step, self.micro = step, -1
        if step < 3:
            return
        # Events are read at a step boundary only. No CPU synchronization per segment.
        times = {}
        for key, pairs in self.samples.items():
            values = []
            for begin, end in pairs:
                if not end.query():
                    end.synchronize()
                values.append(begin.elapsed_time(end))
            times[key] = values
        self.samples.clear()
        if self.policy is None:
            rows = combine(_gather(self.costs(times)))
            self.policy = Policy(rows, self.pool.capacity, self.manager.arena.pool.nbytes)
            self.policy.blocked.update(set().union(*_gather(self.missed)))
            self.policy.seed()
            logger.info("Adaptive calibration misses=%s", sorted(self.policy.blocked))
            self.missed.clear()
            if not dist.is_initialized() or dist.get_rank() == 0:
                for i, row in enumerate(rows):
                    logger.info("S1_COST layer=%d score=%.3f %s", i // 2 + 1, row.score, row)
        else:
            local = {i: (sum(v), max(v)) for (i, tag), v in times.items() if tag == "wait" and v}
            peers = _gather((local, self.missed))
            self.policy.observe(peers)
            logger.info(
                "S1_GUARD step=%d local_wait_ms=%.4f max_ms=%.4f missed=%s",
                step,
                sum(v[0] for v in local.values()),
                max((v[1] for v in local.values()), default=0),
                sorted(self.missed),
            )
        self.missed.clear()
        self.selected = self.policy.active.copy()
        logger.info(
            "S1_PLAN step=%d chosen=%s resident=%s",
            step + 1,
            [(i // 2 + 1, self.kinds[i]) for i in sorted(self.selected)],
            None,
        )
