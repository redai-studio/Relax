# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Routed NVFP4 forward, checkpoint recompute and backward on a symmetric MoK
EP workspace."""

from collections import Counter
from dataclasses import dataclass, field

import torch
import triton

from . import kernels
from .operands import Operand, from_te


@dataclass
class GemmChecks:
    """Track operand layouts and GEMM coverage on one layer during warmup."""

    calls: Counter = field(default_factory=Counter)
    shapes: set[tuple[int, int, int, int]] = field(default_factory=set)


@dataclass
class Weights:
    operands: tuple[Operand, ...]
    addresses: tuple[int, ...]


def weight_view(parameters, *, column: bool) -> Weights:
    from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Tensor

    converted = []
    for param in parameters:
        if not isinstance(param, NVFP4Tensor):
            raise TypeError("The MoK routed expert parameter must own NVFP4 storage")
        converted.append(from_te(param, columnwise=column))
    addresses = tuple(t.data_ptr() for v in converted for t in (v.packed, v.block_scales, v.amax))
    return Weights(tuple(converted), addresses)


def _main_grad_tables(module):
    """Resolve this backward's full communication views; never retain them
    across RS."""
    if getattr(module, "ddp_nvfp4_compute", False):
        from megatron.core.transformer.moe.megakernel.parameter_bridge import main_grad_buffer

        return tuple(
            tuple(main_grad_buffer(p) for p in params)
            for params in (module.routed_fc1_parameters, module.routed_fc2_parameters)
        )
    params = module.autograd_routed_parameters
    if not all(getattr(p, "__fsdp_param__", False) for p in params):
        raise RuntimeError("MoK NVFP4 backward must follow the native FSDP backward all-gather")
    grads = tuple(p.get_main_grad() for p in params)
    if not all(
        g.is_contiguous() and g.shape == p.shape and g.dtype in (torch.float32, torch.bfloat16)
        for p, g in zip(params, grads, strict=True)
    ):
        raise RuntimeError("Expected full contiguous FSDP gradient communication views")
    scratch = [g for p, g in zip(params, grads, strict=True) if p.overwrite_main_grad]
    if scratch:
        torch._foreach_zero_(scratch)
    result = []
    for group in (grads[: module.num_local_experts], grads[module.num_local_experts :]):
        if len({g.dtype for g in group}) != 1:
            raise RuntimeError("A projection's gradient destinations must share a dtype")
        result.append(group)
    return tuple(result)


def _weights(module):
    ddp = getattr(module, "ddp_nvfp4_compute", False)
    if ddp and module._routed_weight_view_cache is not None:
        return module._routed_weight_view_cache
    if not ddp and not module.fsdp_nvfp4_compute:
        raise RuntimeError("Expected MFSDP expert shard ownership")
    from transformer_engine.pytorch.tensor.nvfp4_tensor import NVFP4Quantizer

    controller = getattr(module, "_nvfp4_cached_gather", None)
    if controller is not None:
        controller.consume(module)
    # Enabled only inside the explicitly bounded forward/backward update window.
    # Use MoK's existing storage cache so load_state_dict, _apply and sleep also
    # invalidate it. Gathered BF16 views and gradient destinations are never cached.
    cache_enabled = getattr(module, "_fsdp_nvfp4_cache_enabled", False)
    if cache_enabled and module._routed_weight_view_cache is not None:
        module._fsdp_nvfp4_cache_hits += 1
        return module._routed_weight_view_cache
    if cache_enabled:
        raise RuntimeError("Missing owner cache during training")
    # DDP already owns the full BF16 matrices. MFSDP materializes them for evaluation.
    q = NVFP4Quantizer(
        rowwise=True, columnwise=True, with_2d_quantization=True, with_rht=False, stochastic_rounding=False
    )
    q.internal = False
    q.optimize_for_gemm = False
    result = []
    for params in (module.routed_fc1_parameters, module.routed_fc2_parameters):
        if any(p.dtype != torch.bfloat16 or p.ndim != 2 or not p.is_contiguous() for p in params):
            raise RuntimeError("NVFP4 compute requires freshly gathered contiguous BF16 weights")
        quantized = tuple(q(p.detach()) for p in params)
        result.extend(weight_view(quantized, column=axis) for axis in (False, True))
    if ddp and module.training:
        module._routed_weight_view_cache = tuple(result)
    return tuple(result)


def _fence(w):
    from mok.ops import barrier_all

    barrier_all(w.barrier_buffer, w.barrier_buffer_ptrs, w.barrier_buffer_multicast_ptr, w.barrier_target)


@dataclass
class _Cast:
    row: tuple
    col: tuple | None


class _Routed:
    def __init__(self, module, workspace, schedule, *, backward):
        self.module = module
        self.checks = getattr(module, "_nvfp4_checks", None)
        self.w = workspace
        self.s = schedule
        self.e = module.num_local_experts
        self.ends = torch.cumsum(schedule.tokens_per_expert, dim=0, dtype=torch.int32)
        self.h, self.f = module.hidden_size, module.intermediate_size
        if self.h % 128 or self.f % 128:
            raise ValueError("NVFP4 MoK projections require H and expert F divisible by 128")
        self.device = workspace.device
        self.sm = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.comm = module.mok_config.bwd_num_comm_sms if backward else module.mok_config.fwd_num_comm_sms
        # Every expert segment starts on a 256-row boundary. Scratch has an asynchronous
        # upper bound; kernel grids stop at the actual GPU-resident padded token count.
        self.cap = min(
            workspace.schedule_capacity,
            workspace.num_local_tokens * workspace.ep_size * min(workspace.topk, self.e) + 255 * self.e,
        )
        self.cap = triton.cdiv(self.cap, 256) * 256
        self.w1, self.w1t, self.w2, self.w2t = _weights(module)
        # Address tables belong to this exact symmetric-memory rendezvous; sleep/wake creates new pointers.
        fields = (
            workspace.x_buffer_ptrs,
            workspace.d_y_buffer_ptrs,
            workspace.router_weight_buffer_ptrs,
            workspace.combine_buffer_ptrs,
            workspace.d_x_routed_buffer_ptrs,
            workspace.d_router_weight_buffer_ptrs,
        )
        cache = getattr(module, "_nvfp4_peer_tables", None)
        key = tuple(tuple(addresses) for addresses in fields)
        if cache is None or len(cache) != 3 or cache[0] != key or cache[1].device != self.device:
            cache = (
                key,
                torch.tensor(key, device=self.device, dtype=torch.int64),
                tuple(all(address % 16 == 0 for address in addresses) for addresses in key),
            )
            module._nvfp4_peer_tables = cache
        self.peer = cache[1]
        self.peer_aligned16 = cache[2]
        self.prob = torch.empty(self.cap if backward else 1, dtype=torch.float32, device=self.device)
        self.placeholder = workspace.x_buffer
        self.zeros = torch.empty(1, dtype=torch.uint8, device=self.device)
        self.seeds = torch.empty(2, dtype=torch.int32, device=self.device)

    def cast(self, source, width, *, values=None, column=False, stochastic=False):
        from .te_cast import cast

        return cast(self, source, width, values=values, column=column, stochastic=stochastic)

    def pack_hidden(self, values: torch.Tensor, row_amax: torch.Tensor, *, dual: bool) -> _Cast:
        """Build FC2 rows and, during recomputation, H16 columns for its weight
        gradient."""
        if (
            self.f not in (512, 640)
            or values.shape != (self.cap, self.f)
            or values.dtype != torch.bfloat16
            or not values.is_contiguous()
            or values.device != self.device
            or row_amax.shape != (self.e,)
            or row_amax.dtype != torch.float32
            or not row_amax.is_contiguous()
            or row_amax.device != self.device
        ):
            raise ValueError("Prepared hidden requires the bounded staged BF16 FC1 contract")

        def plane(maximum):
            return (
                torch.empty(self.cap * self.f // 2, dtype=torch.uint8, device=self.device),
                torch.empty(self.cap * self.f // 16, dtype=torch.uint8, device=self.device),
                maximum,
            )

        row = plane(row_amax)

        col = plane(torch.zeros_like(row_amax)) if dual else (self.zeros, self.zeros, row_amax)
        passes = ((True, False, True), (False, True, False)) if dual else ((True, False, False),)
        for emit_row, emit_column, prepare_column in passes:
            kernels.pack_staged[(self.sm * 8,)](
                values,
                self.ends,
                row[2],
                col[2],
                row[0],
                row[1],
                col[0],
                col[1],
                self.seeds,
                E=self.e,
                EPAD=triton.next_power_of_2(self.e),
                WIDTH=self.f,
                STRIDE=self.f,
                ROW=emit_row,
                COLUMN=emit_column,
                PREPARE_COLUMN=prepare_column,
                STOCHASTIC=False,
                SIGN_MASK=0xD7E8,
                BR=64 if emit_column else 16,
                BC=64 if emit_column else 128,
                WIDE_COLUMN=True,
                RANDOM4=False,
                # A single warp keeps the H16 exchange and column packing local.
                num_warps=1 if dual else 4,
                num_stages=1,
            )
        return _Cast(row, col if dual else None)

    def project(self, a, weights, n, k, scatter=None):
        if self.checks is not None:
            self.checks.shapes.add((self.cap, self.w.num_local_tokens, self.w.ep_size, self.w.schedule_capacity))
            if a[0].dtype != torch.uint8 or a[1].dtype != torch.uint8 or a[2].dtype != torch.float32:
                raise RuntimeError("The actual GEMM activation is not packed NVFP4")
            if any(v.packed.dtype != torch.uint8 or v.block_scales.dtype != torch.uint8 for v in weights.operands):
                raise RuntimeError("The actual GEMM weight is not packed NVFP4")
            direction = next(
                name
                for item, name in (
                    (self.w1, "fc1_fwd"),
                    (self.w2, "fc2_fwd"),
                    (self.w1t, "fc1_dgrad"),
                    (self.w2t, "fc2_dgrad"),
                )
                if item is weights
            )
            self.checks.calls[direction] += 1
        if scatter is not None:
            from .fi_peer import project

            return project(self, a, weights, n, k, scatter)
        from .te_gemm import project

        return project(self, a, weights, n, k)

    def accum(self, a, b, m, n, table, dtype=torch.bfloat16):
        from .te_gemm import accum

        if dtype not in (torch.bfloat16, torch.float32):
            raise RuntimeError("MoK gradient accumulation requires BF16 or FP32 views")
        if self.checks is not None:
            self.checks.calls["fc1_wgrad" if m == 2 * self.f else "fc2_wgrad"] += 1
        return accum(self, a, b, m, n, table)


class RoutedNVFP4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, module, x, prob, top, *params):
        from megatron.core.transformer.moe.megakernel.mok.runtime import _live_ep_group
        from mok import functional
        from transformer_engine.pytorch.distributed import in_fp8_activation_recompute_phase

        ep_group = _live_ep_group(module.ep_group)
        ddp = getattr(module, "ddp_nvfp4_compute", False)
        # In DDP, module precision is local and TE has no global checkpoint context.
        recompute = params[0] if ddp else in_fp8_activation_recompute_phase()
        w = functional.get_workspace(
            module.mok_config,
            ep_group,
            device=x.device,
            num_local_tokens=x.shape[0],
            hidden_size=x.shape[1],
            topk=top.shape[1],
        )
        x_plan = module.training and getattr(module, "_fsdp_nvfp4_cache_enabled", False)
        if x_plan or ddp:
            from .x_replay import plan, quantize_x

        if not recompute:
            from . import source_dispatch
            from .dy_dispatch import publish_x

            publish_x(w, x, 128, local=True)
            w.router_weight_buffer.copy_(prob)
            source_maximum = source_dispatch.prepare(w, w.x_buffer, top, ep_group, module.num_local_experts)
            if x_plan:
                module._nvfp4_forward_overlap.launch()
            # The routing barrier publishes the newly packed source scratch.
            # The prior call's final fence protects its reuse from native dX.
            if x_plan:
                s = plan(module, w, top, recompute=False)
                info = module._x_replay_stats
                if info["update"] in (1, 5) and "x_check" not in info:
                    from .wire_checks import _metrics

                    _metrics(info, "x_check", w.x_buffer, x)
            else:
                s = functional.build_schedule(w, module.mok_config, top, num_local_experts=module.num_local_experts)
        elif x_plan or ddp:
            from .dy_dispatch import publish_x

            publish_x(w, x, 128)
            w.router_weight_buffer.copy_(prob)
            if x_plan:
                s = plan(module, w, top, recompute=True)
            else:
                s = functional.build_schedule(w, module.mok_config, top, num_local_experts=module.num_local_experts)
        else:
            raise RuntimeError("Recomputation without a training cache")
        run = _Routed(module, w, s, backward=False)

        from .fc1_fusion import project

        qx = quantize_x(run, x) if recompute else source_dispatch.gather(run, source_maximum)
        gu, values, row_max = project(run, qx.row, recompute=recompute)
        xcol = qx.col if recompute else None
        del qx
        hidden = run.pack_hidden(values, row_max, dual=recompute)
        del values, row_max
        from .row_scale import combine_row

        run._wire_mode = "row32"
        run.project(hidden.row, run.w2, run.h, run.f, scatter=3)
        _fence(w)
        counters = module._x_replay_stats if x_plan else {}
        y = combine_row(w, s.top_experts, weighted=True, tile=512, counters=counters)
        if x_plan:
            from .wire_checks import validate_peer

            counters["fc2_recompute" if recompute else "fc2_forward"] += 1
            y = validate_peer(run, hidden.row, run.w2, run.f, y, forward=True)
        ctx.module, ctx.workspace, ctx.schedule = module, w, s
        ctx.activation_cache = (xcol, hidden.col, gu) if recompute else None
        ctx.save_for_backward(prob)
        return y

    @staticmethod
    def backward(ctx, dy):
        module, w, s = ctx.module, ctx.workspace, ctx.schedule
        (prob,) = ctx.saved_tensors
        run = _Routed(module, w, s, backward=True)
        if ctx.activation_cache is None or any(q is None for q in ctx.activation_cache):
            raise RuntimeError("Expected saved NVFP4 X/hidden columns and G/U")
        from .dy_dispatch import publish

        run._wire_dy = 256
        publish(w, dy, run._wire_dy)
        from .wire_checks import validate_published

        validate_published(run, dy)
        w.router_weight_buffer.copy_(prob)
        _fence(w)
        saved = ctx.activation_cache
        ctx.activation_cache = None

        xcol, hcol, gu = saved
        del saved
        qdy = run.cast(2, run.h, column=True, stochastic=True)
        dh = run.project(qdy.row, run.w2t, run.f, run.h)

        tables = _main_grad_tables(module)
        run.accum(qdy.col, hcol, run.h, run.f, tables[1], tables[1][0].dtype)
        module._x_replay_stats["used_column"] += 1
        del qdy, hcol
        dg = torch.empty((run.cap, 2 * run.f), dtype=torch.bfloat16, device=run.device)
        # More independent tiles hide the peer dP stores without changing
        # the four-warp reduction order for each route.
        kernels.swiglu_backward[(run.sm * 16,)](
            gu,
            dh,
            run.prob,
            dg,
            s.peer_rank,
            s.peer_token_idx,
            run.peer[5],
            run.ends,
            E=run.e,
            F=run.f,
            BF=triton.next_power_of_2(run.f),
            num_warps=4,
            num_stages=1,
        )
        del gu, dh
        qdg = run.cast(
            0,
            2 * run.f,
            values=dg,
            column=True,
            stochastic=True,
        )
        del dg
        from .row_scale import combine_row as combine

        run._wire_mode = "row16"
        side = module._nvfp4_dx_stream
        if side is not None:
            from .fi_peer import planes

            # Keep the weight cache on its owner's stream. Only temporary dX
            # metadata and the peer GEMM execute on the auxiliary stream.
            planes(run.w1t)
            main = torch.cuda.current_stream()
            side.wait_stream(main)
            run.dx_percent = 40
            with torch.cuda.stream(side):
                run.project(qdg.row, run.w1t, run.h, 2 * run.f, scatter=4)
        run.accum(qdg.col, xcol, 2 * run.f, run.h, tables[0], tables[0][0].dtype)
        if side is not None:
            main.wait_stream(side)
            del run.dx_percent
        else:
            run.project(qdg.row, run.w1t, run.h, 2 * run.f, scatter=4)
        _fence(w)
        dx = combine(w, s.top_experts, weighted=False, tile=512, counters=run.module._x_replay_stats)
        from .wire_checks import validate_peer

        dx = validate_peer(run, qdg.row, run.w1t, 2 * run.f, dx, forward=False)
        dp = w.d_router_weight_buffer.masked_fill(s.top_experts < 0, 0.0)
        inputs = (None, dx, dp, None)
        if getattr(module, "ddp_nvfp4_compute", False):
            inputs += (None,)  # caller's grad mode
        return *inputs, *module.finish_routed_weight_gradients()
