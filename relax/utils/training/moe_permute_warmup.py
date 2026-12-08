# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Preload Transformer Engine's Qwen4 MoE permutation in the Actor context."""

from __future__ import annotations

import ctypes
import json
import os
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from typing import Any

from relax.utils.logging_utils import get_logger


logger = get_logger(__name__)
_WARMED: set[tuple[int, int, int, tuple[int, int, int]]] = set()
_GEOMETRY = (2048, 256, 8)
_ROWS = (256, 512)
_TARGET = "_unpermute_kernel"


class _WarmupError(RuntimeError):
    """An error safe to report to every training rank."""


@lru_cache(maxsize=1)
def _context_functions() -> tuple[Any, Any]:
    driver = ctypes.CDLL("libcuda.so.1")
    get_current = driver.cuCtxGetCurrent
    get_current.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    get_current.restype = ctypes.c_int
    get_id = driver.cuCtxGetId
    get_id.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong)]
    get_id.restype = ctypes.c_int
    return get_current, get_id


def _cuda_context_id() -> int:
    get_current, get_id = _context_functions()
    context = ctypes.c_void_p()
    context_id = ctypes.c_ulonglong()
    if get_current(ctypes.byref(context)) or not context or get_id(context, ctypes.byref(context_id)):
        raise _WarmupError("Cannot identify the active CUDA context")
    return context_id.value


@contextmanager
def _observe_target(target: Any, runtime: Any) -> Iterator[dict[str, Counter[str]]]:
    counts: dict[str, Counter[str]] = {name: Counter() for name in ("load_start", "load_end", "bench")}
    original_bench = target._bench
    had_override = "_bench" in vars(target)

    def count_start(_module, _function, name, _metadata, kernel_hash):
        if name == _TARGET:
            counts["load_start"][kernel_hash] += 1

    def count_end(_module, _function, name, _metadata, kernel_hash):
        if name == _TARGET:
            counts["load_end"][kernel_hash] += 1

    def count_bench(*args, **kwargs):
        counts["bench"][_TARGET] += 1
        return original_bench(*args, **kwargs)

    start = runtime.kernel_load_start_hook
    end = runtime.kernel_load_end_hook
    start.add(count_start)
    end.add(count_end)
    target._bench = count_bench
    try:
        yield counts
    finally:
        if had_override:
            target._bench = original_bench
        else:
            del target._bench
        end.remove(count_end)
        start.remove(count_start)


def _check_reference(torch: Any, value: Any, expected: Any, label: str) -> None:
    if not bool(torch.isfinite(value).all()) or not torch.equal(value, expected):
        raise _WarmupError(f"TE MoE warm-up failed {label} reference comparison")


def _run_case(
    torch: Any, device: Any, rows: int, geometry: tuple[int, int, int], permute: Any, unpermute: Any
) -> None:
    hidden_size, experts, topk = geometry
    row = torch.arange(rows, device=device)
    column = torch.arange(hidden_size, device=device)
    expert = torch.arange(experts, device=device)
    route = (row[:, None] + torch.arange(topk, device=device)) % experts
    mask = torch.zeros((rows, experts), dtype=torch.bool, device=device).scatter_(1, route, True)
    hidden = (((row[:, None] + column) % 17 - 8) / 16).to(torch.bfloat16).requires_grad_()
    # TE treats zero-probability routed rows as padding and clears their activations.
    probs = ((((row[:, None] + expert) % 13) + 1) / 16).to(torch.float32).requires_grad_()
    permuted, permuted_probs, row_map = permute(hidden, probs, mask, rows * topk)
    restored = unpermute(permuted, row_map, restore_shape=hidden.shape)

    # TE's mask map lays out rows by expert first and source row second.
    expert_ids, row_ids = mask.t().nonzero(as_tuple=True)
    _check_reference(torch, permuted, hidden.detach().index_select(0, row_ids), "permuted activations")
    _check_reference(torch, permuted_probs, probs.detach()[row_ids, expert_ids], "permuted probabilities")
    _check_reference(torch, restored, hidden.detach() * topk, "unpermuted activations")
    restored_grad = torch.full_like(restored, 0.125, memory_format=torch.contiguous_format)
    prob_grad = torch.full_like(permuted_probs, 0.25, memory_format=torch.contiguous_format)
    grad_hidden, grad_probs = torch.autograd.grad(
        (restored, permuted_probs), (hidden, probs), (restored_grad, prob_grad)
    )
    _check_reference(torch, grad_hidden, restored_grad * topk, "activation gradient")
    _check_reference(torch, grad_probs, mask.to(torch.float32) * 0.25, "probability gradient")


def _warm_device(device_index: int, geometry: tuple[int, int, int]) -> list[dict[str, Any]]:
    import torch
    import triton
    from transformer_engine.common.triton.permutation import _unpermute_kernel
    from transformer_engine.pytorch import moe_permute_with_probs, moe_unpermute

    from relax.utils.memory_saver import unmanaged_tms_allocations

    device = torch.device("cuda", device_index)
    scratch = unmanaged_tms_allocations()
    if isinstance(scratch, nullcontext):
        scratch = torch.cuda.use_mem_pool(torch.cuda.MemPool(), device=device)
    results = []
    with scratch, torch.random.fork_rng(devices=[device_index]), torch.enable_grad():
        # The allocator pool is thread-local. Keep this isolated backward on
        # the calling thread and restore the standard autograd setting on exit.
        with torch.autograd.set_multithreading_enabled(False):
            for rows in _ROWS:
                with _observe_target(_unpermute_kernel, triton.knobs.runtime) as counts:
                    _run_case(torch, device, rows, geometry, moe_permute_with_probs, moe_unpermute)
                    torch.cuda.synchronize(device)
                if counts["load_start"] != counts["load_end"]:
                    raise _WarmupError("TE MoE warm-up observed an incomplete target module load")
                results.append(
                    {
                        "rows": rows,
                        "target_bench": counts["bench"].total(),
                        "target_module_load_start": counts["load_start"].total(),
                        "target_module_load_end": counts["load_end"].total(),
                        "target_module_hashes": sorted(counts["load_end"]),
                    }
                )
    if results[-1]["target_bench"] or results[-1]["target_module_load_start"]:
        raise _WarmupError("TE MoE warm-up second length entered target module load or autotune")
    return results


def warmup_before_train_step(
    args: Any,
    rollout_id: int,
    step_id: int,
    _model: Any,
    _optimizer: Any,
    _scheduler: Any,
) -> None:
    """Warm once per Actor CUDA context and geometry, including resumed
    runs."""
    import torch
    import torch.distributed as dist

    from relax.backends.megatron.weight_update.utils import raise_if_any_rank_failed
    from relax.utils.distributed_utils import get_gloo_group

    group = get_gloo_group()
    context_error = None
    key = None
    try:
        geometry = (args.hidden_size, args.num_experts, args.moe_router_topk)
        device = torch.cuda.current_device()
        key = (os.getpid(), device, _cuda_context_id(), geometry)
    except Exception as error:
        context_error = type(error).__name__

    # Rendezvous after prior host launches and agree before any rank can return.
    # A context lookup failure takes precedence over cold and warm ranks.
    already_warmed = key in _WARMED
    readiness = torch.tensor(-1 if context_error else int(already_warmed), dtype=torch.int32, device="cpu")
    dist.all_reduce(readiness, op=dist.ReduceOp.MIN, group=group)
    status = readiness.item()
    if status == 1:
        return
    if status < 0:
        raise_if_any_rank_failed(context_error, group, "TE MoE warm-up context lookup failed")
    assert key is not None
    pid, device, context_id, geometry = key

    # Every rank must finish draining prior GPU work before any cold rank loads modules.
    drain_error = None
    try:
        torch.cuda.synchronize(device)
    except Exception as error:
        drain_error = type(error).__name__
    raise_if_any_rank_failed(drain_error, group, "TE MoE warm-up CUDA drain failed")

    result = None
    local_error = None
    if not already_warmed:
        try:
            if (
                geometry != _GEOMETRY
                or not args.bf16
                or args.moe_router_dtype != "fp32"
                or not args.moe_permute_fusion
                or args.moe_token_dispatcher_type != "alltoall"
                or getattr(args, "moe_router_padding_for_quantization", False)
                or getattr(args, "moe_expert_capacity_factor", None) is not None
            ):
                raise _WarmupError("TE MoE warm-up requires the configured Qwen4 BF16 unpadded AlltoAll geometry")
            result = _warm_device(device, geometry)
        except _WarmupError as error:
            local_error = str(error)
        except Exception as error:
            local_error = type(error).__name__
    raise_if_any_rank_failed(local_error, group, "TE MoE warm-up execution failed")
    if already_warmed:
        return

    _WARMED.add(key)
    logger.info(
        "TE MoE permutation warm-up %s",
        json.dumps(
            {
                "rank": dist.get_rank(group=group),
                "pid": pid,
                "device": device,
                "cuda_context_id": context_id,
                "rollout_id": rollout_id,
                "step_id": step_id,
                "cases": result,
            }
        ),
    )
